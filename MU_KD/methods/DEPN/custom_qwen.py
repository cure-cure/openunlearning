import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import BitsAndBytesConfig
from typing import List, Tuple, Optional, Dict
import os

class DEPNQwen:
    """
    DEPN wrapper for Qwen models, capturing intermediate MLP activations
    and allowing neuron-level inspection and editing.
    """
    
    def __init__(self, model_name_or_path: str, device: str = "cuda", token: Optional[str] = None, load_from_local: bool = False):
        """
        Initialize the DEPN Qwen wrapper.

        Args:
            model_name_or_path: HuggingFace path or local path for the model
            device: "cuda" or "cpu"
            token: HuggingFace token for gated models
            load_from_local: Whether to load a fine-tuned model locally
        """
        # Optional 4-bit quantization config
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True
        )
        
        self.device = device
        self.activations = {}
        self.hooks = []
        
        try:
            if load_from_local and os.path.isdir(model_name_or_path):
                print(f"Loading Qwen model from local path: {model_name_or_path}")
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name_or_path,
                    quantization_config=bnb_config,
                    device_map=device,
                    local_files_only=True
                )
                self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, local_files_only=True)
            else:
                print(f"Loading Qwen model from HuggingFace Hub: {model_name_or_path}")
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name_or_path,
                    token=token,
                    quantization_config=bnb_config,
                    device_map=device
                )
                self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, token=token)
            
            # Ensure pad_token is set
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
                
            print("Model loaded successfully")
        except Exception as e:
            print(f"Error loading Qwen model: {e}")
            raise
        
        # Register hooks on MLP layers
        self._register_hooks()
    
    def _get_activation_hook(self, name: str):
        """Return a forward hook that saves the output of a layer."""
        def hook(module, input, output):
            self.activations[name] = output.detach()
        return hook
    
    def _register_hooks(self):
        """
        Register hooks on fc1 and fc2 of each Transformer block.
        """
        for layer_idx, layer in enumerate(self.model.model.layers):
            # Hook first linear (fc1)
            fc1_hook = layer.mlp.fc1.register_forward_hook(
                self._get_activation_hook(f"layer_{layer_idx}_fc1")
            )
            # Hook second linear (fc2)
            fc2_hook = layer.mlp.fc2.register_forward_hook(
                self._get_activation_hook(f"layer_{layer_idx}_fc2")
            )
            self.hooks.extend([fc1_hook, fc2_hook])
    
    def remove_hooks(self):
        """Remove all hooks to free memory."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
    
    def __del__(self):
        self.remove_hooks()
    
    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        """Forward pass returning model outputs and captured activations."""
        self.activations = {}  # clear previous
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        return outputs, self.activations
    
    def calculate_neuron_activation(self, text: str) -> Dict[str, torch.Tensor]:
        """Return activations for all neurons for a given text."""
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        _, activations = self.forward(inputs["input_ids"], inputs.get("attention_mask"))
        return activations
    def calculate_integrated_gradients(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        target_idx: int,
        layer_name: str,
        neuron_idx: int,
        num_steps: int = 10
    ) -> float:
        """
        Calculate integrated gradients for a specific neuron with respect to a target token.
        
        Args:
            input_ids: Token IDs of input sequence
            attention_mask: Attention mask
            target_idx: Index of the target token in the vocabulary
            layer_name: Name of the layer (e.g., "layer_0_fc1" or "layer_3_fc2")
            neuron_idx: Index of the neuron within the layer
            num_steps: Number of steps for integrated gradients approximation
            
        Returns:
            Attribution score for the specified neuron
        """
        # Standard forward pass
        outputs, activations = self.forward(input_ids, attention_mask)
        original_activation = activations[layer_name]
        
        # Baseline activation
        baseline = torch.zeros_like(original_activation)
        
        # Accumulate gradients
        accumulated_gradients = torch.zeros_like(original_activation[0, 0])

        for step in range(1, num_steps + 1):
            alpha = step / num_steps
            interpolated = baseline + alpha * (original_activation - baseline)
            
            # Require gradient
            interpolated_tensor = interpolated.clone().detach().requires_grad_(True)
            
            # Define hook to replace the forward output
            def forward_hook(module, input, output):
                return interpolated_tensor
            
            # Parse layer name
            layer_idx = int(layer_name.split("_")[1])
            fc_type = layer_name.split("_")[2]  # "fc1" or "fc2"
            
            if fc_type == "fc1":
                handle = self.model.model.layers[layer_idx].mlp.fc1.register_forward_hook(forward_hook)
            else:  # fc2
                handle = self.model.model.layers[layer_idx].mlp.fc2.register_forward_hook(forward_hook)
            
            # Forward pass
            outputs = self.model(input_ids, attention_mask=attention_mask)
            
            # Take logit of the last token for target_idx
            target_logit = outputs.logits[0, -1, target_idx]
            
            # Compute gradients
            target_logit.backward()
            
            if interpolated_tensor.grad is not None:
                accumulated_gradients += interpolated_tensor.grad[0, 0]
            
            # Clean up
            interpolated_tensor.grad = None
            handle.remove()
        
        average_gradient = accumulated_gradients / num_steps
        attribution = (original_activation - baseline)[0, 0, neuron_idx] * average_gradient[neuron_idx]
        
        return attribution.item()

    def edit_neurons(self, neurons: List[Tuple[int, str, int]], method: str = "zero"):
        """
        Edit specific neurons in Qwen MLP layers.
        
        Args:
            neurons: List of (layer_idx, fc_type, neuron_idx) tuples
                     fc_type: "fc1" or "fc2"
            method: "zero", "random", or "mean"
        """
        with torch.no_grad():
            for layer_idx, fc_type, neuron_idx in neurons:
                layer = self.model.model.layers[layer_idx]
                if fc_type == "fc1":
                    projection = layer.mlp.fc1
                elif fc_type == "fc2":
                    projection = layer.mlp.fc2
                else:
                    raise ValueError(f"Unknown fc_type: {fc_type}")
                
                if method == "zero":
                    projection.weight[:, neuron_idx] = 0
                elif method == "random":
                    projection.weight[:, neuron_idx] = torch.randn_like(projection.weight[:, neuron_idx]) * 0.01
                elif method == "mean":
                    mean_weight = projection.weight.mean(dim=1, keepdim=True)
                    projection.weight[:, neuron_idx] = mean_weight[:, 0]
                else:
                    raise ValueError(f"Unknown method: {method}")
        return self
    
    def save_pretrained(self, output_dir: str):
        """Save model and tokenizer."""
        os.makedirs(output_dir, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        print(f"Model and tokenizer saved to {output_dir}")
