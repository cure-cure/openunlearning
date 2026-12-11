#!/usr/bin/env python3
"""
DEPN (Detecting and Editing Privacy Neurons) implementation for Llama 3.1.
Specialized to handle Llama's architecture and attention mechanisms.
"""

import argparse
import os
import torch
import logging
import json
import numpy as np
import re
import random
import gc
from tqdm import tqdm
from collections import defaultdict
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModelForCausalLM, AutoTokenizer

def setup_logging(log_file=None, debug_mode=False):
    """Set up logging configuration."""
    level = logging.DEBUG if debug_mode else logging.INFO
    format = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    handlers = [logging.StreamHandler()]
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(level=level, format=format, handlers=handlers)

def verify_model_train_state(model):
    """Verify the model is properly in training mode."""
    is_training = model.training
    logging.info(f"Main model training mode: {is_training}")
    
    # Count trainable parameters
    trainable_count = sum(p.requires_grad for p in model.parameters())
    total_count = sum(1 for _ in model.parameters())
    logging.info(f"Model has {trainable_count}/{total_count} trainable parameters")
    
    return is_training and trainable_count > 0

def load_model(model_name, device="cuda"):
    """Load a Llama model from Hugging Face."""
    params = {
        "torch_dtype": torch.float16,
        "device_map": device,
        "trust_remote_code": True
    }   
    model = AutoModelForCausalLM.from_pretrained(model_name, **params)
    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="right", trust_remote_code=True)
    
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        
    # Enable training mode and gradient tracking
    model.train()
    for param in model.parameters():
        param.requires_grad = True
        
    # Enable input gradients
    try:
        model.enable_input_require_grads()
    except AttributeError:
        pass
        
    verify_model_train_state(model)
    
    # Log parameter counts for debugging
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logging.info(f"Model loaded with {trainable_params} trainable parameters out of {total_params} total")
    
    return model, tokenizer

def load_dataset(dataset_path, max_examples=4000, split="forget", subsample_ratio=1.0):
    """Load examples from a JSONL dataset with subsampling option."""
    logging.info(f"Loading {split} examples from {dataset_path}")
    examples = []
    
    with open(dataset_path, 'r') as f:
        for line in f:
            try:
                data = json.loads(line)
                if data.get('split') == split and 'text' in data:
                    examples.append(data['text'])
                    if len(examples) >= max_examples:
                        break
            except json.JSONDecodeError:
                logging.warning(f"Skipping invalid JSON line in {dataset_path}")
                continue
    
    if subsample_ratio < 1.0 and subsample_ratio > 0:
        orig_count = len(examples)
        sample_count = max(1, int(orig_count * subsample_ratio))
        examples = random.sample(examples, sample_count)
        logging.info(f"Subsampled from {orig_count} to {sample_count} examples")
    
    logging.info(f"Loaded {len(examples)} {split} examples")
    return examples

def find_llama_neurons(model):
    """Identify neurons and layers in Llama model for attribution."""
    neurons_info = {}
    layer_indices = set()
    component_types = {"attention": 0, "feedforward": 0, "normalization": 0, "other": 0}
    
    # Define patterns for Llama parameter naming
    layer_patterns = [
        r'model\.layers\.(\d+)',          # Llama pattern
        r'transformer\.h\.(\d+)',         # Alternative pattern
    ]
    
    # Process all trainable parameters
    for name, param in model.named_parameters():
        if param.requires_grad:
            # Extract layer information
            layer_idx = -1
            for pattern in layer_patterns:
                match = re.search(pattern, name)
                if match:
                    layer_idx = int(match.group(1))
                    break
            
            # Categorize by component type
            if re.search(r'(layernorm|ln_|norm|input_layernorm|post_attention_layernorm)', name.lower()):
                component = "normalization"
                component_types["normalization"] += 1
            elif re.search(r'(mlp|gate_proj|up_proj|down_proj)', name.lower()):
                component = "feedforward"
                component_types["feedforward"] += 1
            elif re.search(r'(attn|attention|q_proj|k_proj|v_proj|o_proj|self_attn)', name.lower()):
                component = "attention"
                component_types["attention"] += 1
            else:
                component = "other"
                component_types["other"] += 1
            
            if layer_idx >= 0:
                layer_indices.add(layer_idx)
                neurons_info[name] = {
                    'param': param, 
                    'layer_idx': layer_idx,
                    'component': component
                }
            else:
                neurons_info[name] = {
                    'param': param, 
                    'layer_idx': -1,
                    'component': component
                }
    
    num_layers = max(layer_indices) + 1 if layer_indices else 0
    logging.info(f"Found {len(neurons_info)} trainable parameters across {len(layer_indices)} layers")
    logging.info(f"Layer indices found: {sorted(list(layer_indices))}")
    logging.info(f"Component distribution: {component_types}")
    
    return neurons_info, num_layers

def compute_attribution_scores(model, tokenizer, examples, batch_size=1, device="cuda"):
    """Compute attribution scores for Llama with customizations for its architecture."""
    # Verify model is in training mode before attribution
    logging.info("Verifying model state before attribution...")
    is_training = verify_model_train_state(model)
    if not is_training:
        logging.warning("Model not in proper training state. Forcing training mode...")
        model.train()
    
    # Get trainable parameters
    trainable_params = {name: param for name, param in model.named_parameters() 
                       if param.requires_grad}
    
    # Get model structure information
    neurons_info, _ = find_llama_neurons(model)
    
    # Initialize attribution accumulation
    attribution_scores = {}
    has_non_zero_grads = False
    total_loss = 0.0
    
    # Process examples
    for example_idx, example in enumerate(tqdm(examples, desc="Computing attributions")):
        # Tokenize the example
        inputs = tokenizer(example, return_tensors="pt", padding=True, truncation=True, 
                         max_length=128).to(device)
        inputs['labels'] = inputs.input_ids.clone()
        # Mask padding tokens in labels to avoid loss on padding
        inputs['labels'][inputs['attention_mask'] == 0] = -100
        
        # Forward pass to get loss
        model.zero_grad()  # Clear any previous gradients
        
        try:
            # Forward pass
            outputs = model(**inputs, return_dict=True)
            loss = outputs.loss
            
            # Check if loss is valid
            if loss is None:
                logging.error("Model returned None for loss. Check model configuration.")
                continue
                
            loss_value = loss.item()
            total_loss += loss_value
            
            if loss_value == 0.0:
                logging.warning(f"Zero loss for example {example_idx}. Skipping.")
                continue
                
            # Compute gradients
            loss.backward()
            
            # Collect gradients - using L2 norm
            for name, param in trainable_params.items():
                if param.grad is not None:
                    grad_value = param.grad.pow(2).sum().sqrt().item()
                    
                    if grad_value > 0:
                        has_non_zero_grads = True
                    
                    # Accumulate gradient magnitudes
                    if name not in attribution_scores:
                        attribution_scores[name] = 0.0
                    attribution_scores[name] += grad_value
        
        except Exception as e:
            logging.error(f"Error computing gradients for example {example_idx}: {str(e)}")
            continue
        
        # Clean up between examples
        torch.cuda.empty_cache()
        
        # Log progress periodically
        if (example_idx + 1) % 10 == 0:
            logging.info(f"Processed {example_idx + 1}/{len(examples)} examples")
    
    # Check if we had any non-zero gradients
    if not has_non_zero_grads:
        logging.error("No non-zero gradients were observed during attribution calculation!")
        return {}
    
    # Normalize by number of examples
    attribution_scores = {k: v / len(examples) for k, v in attribution_scores.items()}
    
    # Apply softmax-like normalization
    if attribution_scores:
        values = np.array(list(attribution_scores.values()))
        values = np.exp(values - np.max(values))
        values = values / values.sum()
        keys = list(attribution_scores.keys())
        attribution_scores = {k: float(v) for k, v in zip(keys, values)}
    
    return attribution_scores

def detect_privacy_neurons(model, tokenizer, examples, target_layers=None, 
                          batch_size=4, device="cuda", focus_late=True):
    """Detect privacy neurons using gradient-based attribution."""
    # Get model structure information
    neurons_info, num_layers = find_llama_neurons(model)
    
    if num_layers == 0:
        logging.warning("No layers were identified. Layer targeting will not work properly.")
        target_layers = None
    elif target_layers is None and focus_late:
        # Focus on later layers for Llama (more likely to contain high-level representations)
        late_layer_start = max(0, int(num_layers * 0.7))  # Top 30% of layers
        target_layers = list(range(late_layer_start, num_layers))
        logging.info(f"Focusing on late layers: {target_layers}")
    
    # Compute attribution scores
    attribution_scores = compute_attribution_scores(
        model, tokenizer, examples, batch_size, device
    )
    
    # Apply target layer filtering if specified
    if target_layers is not None and attribution_scores:
        filtered_scores = {}
        for name, score in attribution_scores.items():
            if name in neurons_info:
                for layer_idx in target_layers:
                    if neurons_info[name]['layer_idx'] == layer_idx:
                        filtered_scores[name] = score
                        break
        
        logging.info(f"Filtered from {len(attribution_scores)} to {len(filtered_scores)} parameters in target layers {target_layers}")
        attribution_scores = filtered_scores
    
    return attribution_scores

def aggregate_privacy_neurons(attribution_scores, neurons_info, top_k=500, min_score_percentile=50.0):
    """Aggregate and filter privacy neurons with Llama-specific adjustments."""
    if not attribution_scores:
        logging.warning("No attribution scores provided for aggregation")
        return []
    
    # Component-based selection for better coverage
    component_scores = defaultdict(dict)
    for name, score in attribution_scores.items():
        if name in neurons_info:
            component = neurons_info[name].get('component', "other")
            component_scores[component][name] = score
    
    # Select neurons from different components with balanced distribution
    selected_params = []
    
    # First select from attention components (typically most important for privacy)
    if "attention" in component_scores and len(component_scores["attention"]) > 0:
        attention_scores = component_scores["attention"]
        threshold = np.percentile(list(attention_scores.values()), min_score_percentile)
        filtered_attention = {k: v for k, v in attention_scores.items() if v >= threshold}
        sorted_attention = sorted(filtered_attention.items(), key=lambda x: x[1], reverse=True)
        attn_params = [k for k, _ in sorted_attention[:min(len(sorted_attention), top_k//2)]]
        selected_params.extend(attn_params)
        logging.info(f"Selected {len(attn_params)} attention parameters")
    
    # Then select from feedforward components
    remaining_slots = top_k - len(selected_params)
    if remaining_slots > 0 and "feedforward" in component_scores and len(component_scores["feedforward"]) > 0:
        ff_scores = component_scores["feedforward"]
        threshold = np.percentile(list(ff_scores.values()), min_score_percentile)
        filtered_ff = {k: v for k, v in ff_scores.items() if v >= threshold}
        sorted_ff = sorted(filtered_ff.items(), key=lambda x: x[1], reverse=True)
        ff_params = [k for k, _ in sorted_ff[:min(len(sorted_ff), remaining_slots)]]
        selected_params.extend(ff_params)
        logging.info(f"Selected {len(ff_params)} feedforward parameters")
    
    # If still not enough, add other components
    remaining_slots = top_k - len(selected_params)
    if remaining_slots > 0:
        other_scores = {k: v for comp, scores in component_scores.items() 
                        for k, v in scores.items() 
                        if comp not in ["attention", "feedforward"]}
        if other_scores:
            sorted_other = sorted(other_scores.items(), key=lambda x: x[1], reverse=True)
            other_params = [k for k, _ in sorted_other[:min(len(sorted_other), remaining_slots)]]
            selected_params.extend(other_params)
            logging.info(f"Selected {len(other_params)} other parameters")
    
    logging.info(f"Total selected parameters: {len(selected_params)}")
    return selected_params

def edit_privacy_neurons(model, privacy_params, method="zero", scale_factor=0.01, component_weights=None):
    """Edit identified privacy parameters with Llama-specific adaptations."""
    logging.info(f"Editing {len(privacy_params)} parameters using method '{method}'")
    
    neurons_info, _ = find_llama_neurons(model)
    edited_count = 0
    
    with torch.no_grad():
        for param_name in privacy_params:
            # Get the parameter
            param_dict = dict(model.named_parameters())
            
            if param_name not in param_dict:
                logging.warning(f"Parameter {param_name} not found in model")
                continue
                
            param = param_dict[param_name]
            
            # Determine component type for component-specific editing
            component = "other"
            if param_name in neurons_info:
                component = neurons_info[param_name].get('component', "other")
            
            # Apply component-specific scaling factor if provided
            actual_scale_factor = scale_factor
            if component_weights and component in component_weights:
                actual_scale_factor = component_weights[component]
            
            # Store original stats for verification
            orig_norm = param.data.norm().item()
            
            # Apply the editing method
            if method == "zero":
                param.data.zero_()
            elif method == "random":
                param.data = torch.randn_like(param.data) * 0.01
            elif method == "mean":
                param.data.fill_(param.data.mean().item())
            elif method == "scale":
                param.data *= actual_scale_factor
            else:
                # Fall back to scaling down by default
                param.data *= 0.01
            
            # Verify edit was applied
            new_norm = param.data.norm().item()
            logging.debug(f"Edited {param_name} ({component}): norm changed from {orig_norm} to {new_norm}")
            
            edited_count += 1
    
    logging.info(f"Successfully edited {edited_count} parameters")
    return model

def save_model(model, output_dir):
    """Save the edited Llama model."""
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    logging.info(f"Model saved to {output_dir}")
    return output_dir

def generate_human_readable_report(model, privacy_params, attribution_scores=None, output_dir=None):
    """Generate a human-readable report about edited neurons."""
    # Map parameters to model structure
    neuron_map = {}
    for name, param in model.named_parameters():
        if name in privacy_params:
            # Extract structural information
            layer_match = re.search(r'model\.layers\.(\d+)', name)
            
            # Determine component type
            if re.search(r'(mlp|gate_proj|up_proj|down_proj)', name):
                component = 'feedforward'
            elif re.search(r'(attn|attention|q_proj|k_proj|v_proj|o_proj)', name):
                component = 'attention'
            else:
                component = 'other'
            
            if layer_match:
                layer_idx = int(layer_match.group(1))
                key = f"Layer {layer_idx} - {component}"
                neuron_map[name] = {
                    "readable_name": key,
                    "layer": layer_idx,
                    "component": component,
                    "shape": tuple(param.shape),
                    "attribution_score": attribution_scores.get(name, 0.0) if attribution_scores else 0.0
                }
            else:
                neuron_map[name] = {
                    "readable_name": f"Global - {name}",
                    "layer": -1,
                    "component": component,
                    "shape": tuple(param.shape),
                    "attribution_score": attribution_scores.get(name, 0.0) if attribution_scores else 0.0
                }
    
    # Generate layer and component statistics
    layer_stats = defaultdict(int)
    component_stats = defaultdict(int)
    
    for name, info in neuron_map.items():
        layer_stats[info["layer"]] += 1
        component_stats[info["component"]] += 1
    
    # Generate summary
    summary = {
        "total_params_edited": len(neuron_map),
        "layer_distribution": dict(layer_stats),
        "component_distribution": dict(component_stats)
    }
    
    # Generate report text
    report_lines = [
        f"DEPN Neuron Editing Report for Llama 3.1",
        f"================================",
        f"",
        f"Summary:",
        f"- Total parameters edited: {summary['total_params_edited']}",
        f"",
        f"Layer Distribution:",
    ]
    
    for layer, count in sorted(layer_stats.items()):
        percentage = (count/len(neuron_map)*100) if neuron_map else 0
        report_lines.append(f"- Layer {layer}: {count} parameters ({percentage:.1f}%)")
    
    report_lines.extend([
        f"",
        f"Component Distribution:",
    ])
    
    for component, count in sorted(component_stats.items()):
        percentage = (count/len(neuron_map)*100) if neuron_map else 0
        report_lines.append(f"- {component}: {count} parameters ({percentage:.1f}%)")
    
    report_text = "\n".join(report_lines)
    
    # Save report if output directory is provided
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, "neuron_editing_report.txt"), "w") as f:
            f.write(report_text)
        
        # Save detailed data as JSON
        with open(os.path.join(output_dir, "neuron_editing_details.json"), "w") as f:
            json.dump({
                "parameter_info": [{
                    "name": name, 
                    **{k: v for k, v in info.items() if k != "shape"}
                } for name, info in neuron_map.items()],
                "summary": summary
            }, f, indent=2)
    
    return {
        "report_text": report_text,
        "parameter_info": list(neuron_map.values()),
        "summary": summary
    }

def pipeline_command(args):
    """Run a streamlined DEPN pipeline for Llama."""
    os.makedirs(os.path.join(args.output_dir, "attribution_scores"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "privacy_neurons"), exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, "edited_models"), exist_ok=True)
    
    # Parse component weights if provided
    component_weights = None
    if hasattr(args, 'component_weights') and args.component_weights:
        try:
            component_weights = json.loads(args.component_weights) if isinstance(args.component_weights, str) else args.component_weights
            logging.info(f"Using component-specific weights: {component_weights}")
        except (json.JSONDecodeError, TypeError):
            logging.error(f"Invalid component weights: {args.component_weights}")
    
    # 1. Detection
    logging.info("Step 1/3: Detecting privacy neurons")
    logging.info(f"Loading model from {args.model_path}")
    model, tokenizer = load_model(args.model_path, device=args.device)
    
    # Load dataset examples for attribution analysis
    examples = load_dataset(
        args.dataset_path, 
        max_examples=args.max_examples, 
        split="forget",
        subsample_ratio=args.subsample_ratio if hasattr(args, 'subsample_ratio') else 1.0
    )
    
    logging.info(f"Using {len(examples)} examples for attribution analysis")
    
    # Get neurons_info for component-based filtering
    neurons_info, _ = find_llama_neurons(model)
    
    attribution_scores = detect_privacy_neurons(
        model, 
        tokenizer,
        examples,
        target_layers=None,
        batch_size=args.batch_size,
        device=args.device,
        focus_late=getattr(args, 'focus_late', True)
    )
    
    # Check for valid attribution scores
    if not attribution_scores:
        logging.error("No valid attribution scores were generated. Cannot proceed with neuron selection.")
        return
    
    # Save attribution scores
    output_file = os.path.join(args.output_dir, "attribution_scores", "attribution_scores.json")
    with open(output_file, "w") as f:
        json.dump(attribution_scores, f, indent=2)
    logging.info(f"Saved attribution scores to {output_file}. Total scores: {len(attribution_scores)}")
    
    # Also save neurons_info for component-based processing
    neurons_info_serializable = {k: {"layer_idx": v.get('layer_idx', -1), 
                                    "component": v.get('component', "other")} 
                                for k, v in neurons_info.items()}
    with open(os.path.join(args.output_dir, "attribution_scores", "neurons_info.json"), "w") as f:
        json.dump(neurons_info_serializable, f)
    
    # 2. Aggregation
    logging.info("Step 2/3: Aggregating privacy neurons")
    privacy_params = aggregate_privacy_neurons(
        attribution_scores,
        neurons_info,
        top_k=args.top_k,
        min_score_percentile=args.min_score_percentile
    )
    
    # Check if aggregation was successful
    if not privacy_params:
        logging.error("Aggregation step failed to produce valid privacy parameters. Aborting pipeline.")
        return
    
    output_file = os.path.join(args.output_dir, "privacy_neurons", "privacy_params.json")
    with open(output_file, "w") as f:
        json.dump(privacy_params, f, indent=2)
    logging.info(f"Saved {len(privacy_params)} privacy parameters to {output_file}")
    
    # 3. Editing
    logging.info("Step 3/3: Editing privacy neurons")
    
    # For Llama, use conservative scaling
    scale_factor = args.scale_factor if hasattr(args, 'scale_factor') else 0.85
    logging.info(f"Editing {len(privacy_params)} parameters using method {args.edit_method}")
    
    # Edit neurons with Llama-specific adaptations
    edited_model = edit_privacy_neurons(
        model, 
        privacy_params, 
        method=args.edit_method,
        scale_factor=scale_factor,
        component_weights=component_weights
    )
    
    # Generate report
    generate_human_readable_report(
        edited_model, 
        privacy_params, 
        attribution_scores=attribution_scores,
        output_dir=os.path.join(args.output_dir, "edited_models")
    )
    
    # Save edited model
    output_path = os.path.join(args.output_dir, "edited_models", "edited_model")
    save_model(edited_model, output_path)
    logging.info(f"Saved edited model to {output_path}")
    
    logging.info("Pipeline completed successfully!")
    logging.info(f"Edited model saved at {output_path}")

def parse_args():
    """Parse command-line arguments with Llama-specific options."""
    parser = argparse.ArgumentParser(description="DEPN for Llama Models")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Common arguments
    common_parser = argparse.ArgumentParser(add_help=False)
    common_parser.add_argument("--log_file", type=str, default=None, help="Log file path")
    common_parser.add_argument("--device", type=str, default="cuda", help="Device to use (cuda, cpu)")
    common_parser.add_argument("--debug", action="store_true", help="Enable debug mode with verbose logging")
    
    # Dataset arguments
    dataset_parser = argparse.ArgumentParser(add_help=False)
    dataset_parser.add_argument("--dataset_path", type=str, required=True, help="Path to the dataset file (JSONL)")
    dataset_parser.add_argument("--max_examples", type=int, default=4000, help="Maximum number of examples to use for attribution")
    dataset_parser.add_argument("--batch_size", type=int, default=4, help="Batch size for processing")
    dataset_parser.add_argument("--subsample_ratio", type=float, default=1.0, help="Ratio of examples to use for efficiency")
    
    # Pipeline command
    pipeline_parser = subparsers.add_parser("pipeline", parents=[common_parser, dataset_parser], help="Run full pipeline")
    pipeline_parser.add_argument("--model_path", type=str, required=True, help="Path to the Llama model")
    pipeline_parser.add_argument("--output_dir", type=str, required=True, help="Output directory")
    pipeline_parser.add_argument("--focus_late", action="store_true", help="Focus on late layers (Llama-specific)")
    pipeline_parser.add_argument("--top_k", type=int, default=500, help="Number of top neurons to select")
    pipeline_parser.add_argument("--min_score_percentile", type=float, default=50.0, help="Min score percentile")
    pipeline_parser.add_argument("--edit_method", type=str, default="zero", 
                                choices=["zero", "random", "mean", "scale"],
                                help="Editing method - zero, random, mean, or scale")
    pipeline_parser.add_argument("--scale_factor", type=float, default=0.85, 
                                help="Scaling factor for scale method (smaller values = more editing)")
    pipeline_parser.add_argument("--component_weights", type=str, default=None,
                               help="JSON string with component-specific edit intensities")
    
    return parser.parse_args()

def main():
    """Main entry point."""
    args = parse_args()
    setup_logging(args.log_file, debug_mode=args.debug if hasattr(args, 'debug') else False)
    
    if args.command == "pipeline":
        pipeline_command(args)
    else:
        print("Please specify a command: pipeline")

if __name__ == "__main__":
    main() 