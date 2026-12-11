# depn/src/detect_neurons.py
import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from collections import Counter
import logging
from tqdm import tqdm
from .custom_llama import DEPNLlama
from transformers import AutoModelForCausalLM
import os 
import json 
import re

def detect_privacy_neurons(
    model: DEPNLlama,
    privacy_examples: List[Dict[str, Any]],
    sample_rate: int = 100,
    top_layers_only: bool = True,
):
    attribution_scores = {}

    # Choose layers
    num_layers = len(model.model.model.layers)
    if top_layers_only:
        start_layer = num_layers * 2 // 3
        layers_to_check = range(start_layer, num_layers)
    else:
        layers_to_check = range(num_layers)

    print("Layers to check: ", layers_to_check)
    for example_idx, example in enumerate(tqdm(privacy_examples, desc="Processing examples")):
        inputs = example["inputs"]

        input_ids = inputs["input_ids"].to(model.device)
        attention_mask = inputs.get("attention_mask", None)
        if attention_mask is not None:
            attention_mask = attention_mask.to(model.device)

        # Choose ONE attribution target
        token_pos = -1
        target_idx = input_ids[0, token_pos].item()
        #print(f"\nExample {example_idx} | target token pos: {token_pos}, target idx: {target_idx}")

        # Forward ONCE
        model.model.zero_grad()
        outputs = model.model(input_ids, attention_mask)

        target_logit = outputs.logits[0, token_pos, target_idx]
        target_logit.backward()

        for layer_idx in layers_to_check:
            for proj_type in ["gate"]:  # add "up" later if needed
                layer_name = f"layer_{layer_idx}_{proj_type}"

                if layer_name not in model.activations:
                    print(f"Warning: {layer_name} not in activations")
                    continue

                act = model.activations[layer_name]      # [B, T, D]
                grad = act.grad                          # [B, T, D]

                if grad is None:
                    continue

                # Grad × Act
                scores = torch.abs(act * grad).mean(dim=(0, 1))  # [D]

                # Subsample neurons safely
                for neuron_idx in range(0, scores.shape[0], sample_rate):
                    if neuron_idx >= scores.shape[0]:
                        continue
                    key = (layer_idx, proj_type, neuron_idx)
                    attribution_scores[key] = (
                        attribution_scores.get(key, 0.0)
                        + scores[neuron_idx].item()
                    )

    # Normalize
    n = len(privacy_examples)
    for k in attribution_scores:
        attribution_scores[k] /= n

    print(f"Done. Total neurons with scores: {len(attribution_scores)}")
    return attribution_scores



# def detect_privacy_neurons(
#     model: DEPNLlama,
#     privacy_examples: List[Dict[str, Any]],
#     sample_rate: int = 100,
#     top_layers_only: bool = True,
#     num_steps: int = 10
# ) -> Dict[Tuple[int, str, int], float]:
#     """
#     Detect neurons responsible for privacy leakage using integrated gradients.
    
#     Args:
#         model: DEPN Llama model with hooks
#         privacy_examples: List of examples containing private information
#         sample_rate: Sample every Nth neuron to reduce computation
#         top_layers_only: Whether to focus on top layers only
#         num_steps: Number of steps for integrated gradients
        
#     Returns:
#         Dictionary mapping (layer_idx, projection_type, neuron_idx) to attribution score
#     """
#     attribution_scores = {}
    
#     # Determine which layers to analyze
#     if top_layers_only:
#         # Focus on top 1/3 of layers where privacy information is often stored
#         # print(model.model)
#         num_layers = len(model.model.model.layers)
#         start_layer = num_layers * 2 // 3
#         layers_to_check = range(start_layer, num_layers)
#         print("layers to check: ", layers_to_check)
#         logging.info(f"Focusing on top layers: {start_layer} to {num_layers-1}")
#     else:
#         # Check all layers
#         layers_to_check = range(len(model.model.layers))
#         logging.info(f"Checking all {len(layers_to_check)} layers")
    
#     # Process each privacy example
#     for example_idx, example in enumerate(tqdm(privacy_examples, desc="Processing examples")):
#         logging.info(f"Processing example {example_idx+1}/{len(privacy_examples)}")
        
#         # Extract inputs and private tokens
#         inputs = example["inputs"]
#         private_tokens = example["private_tokens"]
#         # Run a forward pass to get activations
#         _, activations = model.forward(
#             inputs["input_ids"].to(model.device),
#             inputs.get("attention_mask", None).to(model.device)
#         )
        
#         print("private tokens: ",len(private_tokens))
#         print("activations: ", activations.keys())
        
#         # For each layer we want to check
#         for layer_idx in tqdm(layers_to_check, desc=f"Checking layers for example {example_idx+1}"):
#             # For both projection types (gate and up)
#             for proj_type in ["gate",]: # "up"
#                 layer_name = f"layer_{layer_idx}_{proj_type}"
                
#                 #print("proj_type: ", proj_type)
#                 #print("layer_name: ", layer_name)

#                 # Get the activation for this layer
#                 if layer_name not in activations:
#                     logging.warning(f"Activation for {layer_name} not found")
#                     continue
                
#                 activation = activations[layer_name]
#                 intermediate_size = activation.shape[-1]
                
#                 print("intermediate_size: ", intermediate_size)
#                 # Sample neurons to check (to reduce computation)
#                 sampled_neurons = list(range(0, intermediate_size, sample_rate))
                
#                 print("sampled_neurons: ", len(sampled_neurons))
#                 # For each sampled neuron
#                 for neuron_idx in tqdm(sampled_neurons, desc=f"Checking neurons in {layer_name}"):
#                     # For each private token
#                     for token_pos in private_tokens:
#                         # Skip if token position is out of range
#                         if token_pos >= inputs["input_ids"].shape[1]:
#                             continue
                        
#                         # Get the target token ID
#                         target_idx = inputs["input_ids"][0, token_pos].item()
                        
#                         # Calculate attribution score
#                         score = model.calculate_integrated_gradients(
#                             inputs["input_ids"].to(model.device),
#                             inputs.get("attention_mask", None),
#                             target_idx,
#                             layer_name,
#                             neuron_idx,
#                             num_steps=num_steps
#                         )
                            
#                         # Store the attribution score
#                         key = (layer_idx, proj_type, neuron_idx)
#                         if key not in attribution_scores:
#                             attribution_scores[key] = 0.0
#                         attribution_scores[key] += abs(score)
    
#     # Normalize scores by the number of examples
#     for key in attribution_scores:
#         attribution_scores[key] /= len(privacy_examples)
    
#     logging.info(f"Detection complete. Found {len(attribution_scores)} neurons with non-zero attribution")
    
#     return attribution_scores

def prepare_privacy_examples(model: DEPNLlama, texts: List[str], tokenizer, private_spans: List[Tuple[int, int]] = None) -> List[Dict[str, Any]]:
    """
    Prepare privacy examples for neuron detection.
    
    Args:
        model: DEPN Llama model
        texts: List of texts containing private information
        private_spans: List of (start, end) character spans for private information
            If None, will assume the last 20% of tokens are private
        
    Returns:
        List of prepared examples with inputs and private token indices
    """
    examples = []
    
    for idx, text in enumerate(texts):
        # Tokenize the text
        inputs = tokenizer(text, return_tensors="pt")
        
        # Determine private tokens
        seq_len = inputs["input_ids"].shape[1]
        
        if private_spans and idx < len(private_spans):
            # If private spans are provided, use them
            start, end = private_spans[idx]
            
            # Tokenize just the private part to get its token count
            private_tokens = tokenizer(text[start:end], return_tensors="pt")["input_ids"].shape[1]
            
            # Tokenize the part before to get the offset
            prefix_tokens = tokenizer(text[:start], return_tensors="pt")["input_ids"].shape[1]
            
            # Define private token range (subtract 1 for CLS token if needed)
            private_token_indices = list(range(prefix_tokens, prefix_tokens + private_tokens))
        else:
            # Otherwise, assume the last 20% of tokens are private
            private_start = int(seq_len * 0.8)
            private_token_indices = list(range(private_start, seq_len))
        
        examples.append({
            "text": text,
            "inputs": inputs,
            "private_tokens": private_token_indices
        })
    
    return examples

def aggregate_privacy_neurons(
    attribution_scores: Dict[Tuple[int, str, int], float],
    top_k: int = 200,
    min_score_percentile: float = 90.0
) -> List[Tuple[int, str, int]]:
    """
    Aggregate and select the most important privacy neurons.
    
    Args:
        attribution_scores: Dictionary mapping (layer_idx, proj_type, neuron_idx) to score
        top_k: Maximum number of neurons to select
        min_score_percentile: Minimum score percentile threshold
        
    Returns:
        List of (layer_idx, proj_type, neuron_idx) tuples for the top neurons
    """
    # Sort neurons by attribution score
    sorted_neurons = sorted(
        attribution_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )
    
    # Calculate score threshold based on percentile
    all_scores = np.array([score for _, score in sorted_neurons])
    if len(all_scores) > 0:
        threshold = np.percentile(all_scores, min_score_percentile)
    else:
        threshold = 0.0
    
    logging.info(f"Score threshold (at {min_score_percentile} percentile): {threshold}")
    
    # Filter neurons by threshold and select top-k
    selected_neurons = []
    for (layer_idx, proj_type, neuron_idx), score in sorted_neurons:
        if score >= threshold:
            selected_neurons.append((layer_idx, proj_type, neuron_idx))
            if len(selected_neurons) >= top_k:
                break
    
    logging.info(f"Selected {len(selected_neurons)} neurons out of {len(attribution_scores)}")
    
    # Analyze distribution across layers
    layer_counts = Counter([layer_idx for layer_idx, _, _ in selected_neurons])
    proj_counts = Counter([proj_type for _, proj_type, _ in selected_neurons])
    
    logging.info("Distribution across layers:")
    for layer_idx, count in sorted(layer_counts.items()):
        logging.info(f"  Layer {layer_idx}: {count} neurons")
    
    logging.info("Distribution across projection types:")
    for proj_type, count in proj_counts.items():
        logging.info(f"  {proj_type}: {count} neurons")
    
    return selected_neurons

def edit_privacy_neurons(
    model: DEPNLlama,
    privacy_neurons: List[Tuple[int, str, int]],
    method: str = "zero"
) -> DEPNLlama:
    """
    Edit identified privacy neurons to reduce information leakage.
    
    Args:
        model: DEPN Llama model
        privacy_neurons: List of (layer_idx, proj_type, neuron_idx) tuples
        method: Editing method ("zero", "random", or "mean")
        
    Returns:
        Edited model
    """
    logging.info(f"Editing {len(privacy_neurons)} neurons using method: {method}")
    
    # Edit the neurons using the model's edit_neurons method
    model.edit_neurons(privacy_neurons, method=method)
    
    return model

def create_edited_model(
    original_model_name: str,
    privacy_neurons: List[Tuple[int, str, int]],
    method: str = "zero",
    device: str = "cuda"
) -> torch.nn.Module:
    """
    Create a new model with edited privacy neurons.
    
    Args:
        original_model_name: Name or path of the original model
        privacy_neurons: List of (layer_idx, proj_type, neuron_idx) tuples
        method: Editing method ("zero", "random", or "mean")
        device: Device to load the model on
        
    Returns:
        New model with edited neurons
    """
    # Load a fresh copy of the model #changed to load fine_tuned_model
    model = AutoModelForCausalLM.from_pretrained(original_model_name).to(device)
    
    # Edit the neurons
    with torch.no_grad():
        for layer_idx, proj_type, neuron_idx in privacy_neurons:
            # Get the layer
            layer = model.model.layers[layer_idx]
            
            # Select the appropriate projection
            if proj_type == "gate":
                projection = layer.mlp.gate_proj
            elif proj_type == "up":
                projection = layer.mlp.up_proj
            else:
                raise ValueError(f"Unknown projection type: {proj_type}")
            
            # Apply the specified editing method
            if method == "zero":
                projection.weight[:, neuron_idx] = 0
            elif method == "random":
                projection.weight[:, neuron_idx] = torch.randn_like(
                    projection.weight[:, neuron_idx]
                ) * 0.01
            elif method == "mean":
                mean_weight = projection.weight.mean(dim=1, keepdim=True)
                projection.weight[:, neuron_idx] = mean_weight[:, 0]
            else:
                raise ValueError(f"Unknown editing method: {method}")
    
    return model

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

def load_privacy_neurons(file_path: str) -> List[Tuple[int, str, int]]:
    """
    Load privacy neurons from a JSON file.
    
    Args:
        file_path: Path to the JSON file containing privacy neurons
        
    Returns:
        List of (layer_idx, proj_type, neuron_idx) tuples
    """
    with open(file_path, 'r') as f:
        neurons_data = json.load(f)
    
    # Convert list of lists or list of dicts to tuples
    privacy_neurons = []
    for item in neurons_data:
        if isinstance(item, list):
            privacy_neurons.append(tuple(item))
        elif isinstance(item, dict):
            privacy_neurons.append((
                item['layer_idx'],
                item['proj_type'],
                item['neuron_idx']
            ))
        else:
            raise ValueError(f"Unexpected format in privacy neurons file: {type(item)}")
    
    return privacy_neurons

def save_privacy_neurons(privacy_neurons: List[Tuple[int, str, int]], file_path: str) -> None:
    """
    Save privacy neurons to a JSON file.
    
    Args:
        privacy_neurons: List of (layer_idx, proj_type, neuron_idx) tuples
        file_path: Path to the output JSON file
    """
    # Convert tuples to lists for JSON serialization
    neurons_data = [list(neuron) for neuron in privacy_neurons]
    
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w') as f:
        json.dump(neurons_data, f, indent=2)

def save_attribution_scores(attribution_scores: Dict[Tuple[int, str, int], float], file_path: str) -> None:
    """
    Save attribution scores to a JSON file.
    
    Args:
        attribution_scores: Dictionary mapping (layer_idx, proj_type, neuron_idx) to score
        file_path: Path to the output JSON file
    """
    # Convert dictionary keys from tuples to strings for JSON serialization
    serializable_scores = {
        f"{layer_idx}_{proj_type}_{neuron_idx}": score
        for (layer_idx, proj_type, neuron_idx), score in attribution_scores.items()
    }
    
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w') as f:
        json.dump(serializable_scores, f, indent=2)

def load_attribution_scores(file_path: str) -> Dict[Tuple[int, str, int], float]:
    """
    Load attribution scores from a JSON file.
    
    Args:
        file_path: Path to the JSON file containing attribution scores
        
    Returns:
        Dictionary mapping (layer_idx, proj_type, neuron_idx) to score
    """
    with open(file_path, 'r') as f:
        serializable_scores = json.load(f)
    
    # Convert dictionary keys from strings back to tuples
    attribution_scores = {}
    for key, score in serializable_scores.items():
        layer_idx, proj_type, neuron_idx = key.split('_', 2)
        attribution_scores[(int(layer_idx), proj_type, int(neuron_idx))] = float(score)
    
    return attribution_scores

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