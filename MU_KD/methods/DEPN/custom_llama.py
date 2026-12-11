import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Dict, List, Tuple, Optional, Union, Any
from transformers import BitsAndBytesConfig
import os

class DEPNLlama:
    """
    Custom wrapper for Llama model that provides access to intermediate activations
    and allows for privacy neuron detection and editing.
    """
    
    def __init__(self, model, tokenizer, device="cuda", lora=True):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.activations = {}
        self.hooks = []
        self.lora = lora
        self._register_hooks()
        
        # Set padding token if needed
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        # Dictionary to store activations captured by hooks
        self.activations = {}
        
        # Register hooks to capture FFN activations
        self.hooks = []
        self._register_hooks()
    
    def _register_hooks(self):
        """Register forward hooks on the feed-forward networks of all layers."""
        
        if self.lora:
            layers = self.model.base_model.model.model.layers
        else:
            layers = self.model.model.layers
        
        for layer_idx, layer in enumerate(layers):
            # Hook for gate projection (first part of SwiGLU)
            gate_hook = layer.mlp.gate_proj.register_forward_hook(
                self._get_activation_hook(f"layer_{layer_idx}_gate")
            )
            
            # Hook for up projection (second part of SwiGLU)
            up_hook = layer.mlp.up_proj.register_forward_hook(
                self._get_activation_hook(f"layer_{layer_idx}_up")
            )
            
            self.hooks.extend([gate_hook, up_hook])
    
    def _get_activation_hook(self, name: str):
        """
        Create a hook function that captures the output of a layer.
        
        Args:
            name: Identifier for the layer
            
        Returns:
            Hook function that stores activations
        """
        def hook(module, input, output):
            # Store a detached copy of the output tensor
            # output.retain_grad()
            #self.activations[name] = output.detach()
            self.activations[name] = output.detach()
        return hook
    
    def remove_hooks(self):
        """Remove all hooks to free memory when done."""
        for hook in self.hooks:
            hook.remove()
        self.hooks = []
    
    def __del__(self):
        """Cleanup hooks when the object is destroyed."""
        self.remove_hooks()
    
    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None):
        """
        Run a forward pass through the model.
        
        Args:
            input_ids: Token IDs of input sequence
            attention_mask: Attention mask for input sequence
            
        Returns:
            Model outputs and captured activations
        """
        # Clear activations from previous forward pass
        self.activations = {}
        
        # Run forward pass
        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        
        # Return both outputs and activations
        return outputs, self.activations
    
    def calculate_neuron_activation(self, text: str) -> Dict[str, torch.Tensor]:
        """
        Calculate activations for all neurons when processing the given text.
        
        Args:
            text: Input text to process
            
        Returns:
            Dictionary of activations for each layer
        """
        # Tokenize input text
        inputs = self.tokenizer(text, return_tensors="pt").to(self.device)
        
        # Run forward pass
        _, activations = self.forward(inputs["input_ids"], inputs.get("attention_mask"))
        
        return activations
    
    # def calculate_integrated_gradients(
    #     self, 
    #     input_ids: torch.Tensor, 
    #     attention_mask: torch.Tensor,
    #     target_idx: int,
    #     layer_name: str,
    #     neuron_idx: int,
    #     num_steps: int = 10
    # ) -> float:
    #     """
    #     Calculate integrated gradients for a specific neuron with respect to a target token.
        
    #     Args:
    #         input_ids: Token IDs of input sequence
    #         attention_mask: Attention mask for input sequence
    #         target_idx: Index of the target token in the vocabulary
    #         layer_name: Name of the layer containing the neuron
    #         neuron_idx: Index of the neuron within the layer
    #         num_steps: Number of steps for integrated gradients approximation
            
    #     Returns:
    #         Attribution score for the specified neuron
    #     """
    #     # Run a standard forward pass to get the original activations
    #     outputs, activations = self.forward(input_ids, attention_mask)
        
    #     # Extract the original activation for the specified layer
    #     original_activation = activations[layer_name]
        
    #     # Create baseline (zero) activation
    #     baseline = torch.zeros_like(original_activation)
        
    #     # We'll accumulate gradients here
    #     accumulated_gradients = torch.zeros_like(original_activation[0, 0])
        
    #     # Calculate integrated gradients with specified number of steps
    #     for step in range(1, num_steps + 1):
    #         # Create interpolated activation for this step
    #         alpha = step / num_steps
    #         interpolated = baseline + alpha * (original_activation - baseline)
            
    #         # Create a copy that requires gradients
    #         interpolated_tensor = interpolated.clone().detach().requires_grad_(True)
            
    #         # Define a hook to replace the activation with our interpolated version
    #         def forward_hook(module, input, output):
    #             return interpolated_tensor
            
    #         # Figure out which layer and projection to hook
    #         layer_idx = int(layer_name.split("_")[1])
    #         proj_type = layer_name.split("_")[2]  # "gate" or "up"
            
    #         if proj_type == "gate":
    #             handle = self.model.model.layers[layer_idx].mlp.gate_proj.register_forward_hook(
    #                 forward_hook
    #             )
    #         else:  # proj_type == "up"
    #             handle = self.model.model.layers[layer_idx].mlp.up_proj.register_forward_hook(
    #                 forward_hook
    #             )
            
    #         # Forward pass with the modified activation
    #         outputs = self.model(input_ids, attention_mask)
            
    #         # Get the logit for the target token
    #         # We'll use the last token's prediction (for simplicity)
    #         target_logit = outputs.logits[0, -1, target_idx]
            
    #         # Compute gradient
    #         target_logit.backward()
            
    #         # Get the gradient for the interpolated tensor
    #         if interpolated_tensor.grad is not None:
    #             accumulated_gradients += interpolated_tensor.grad[0, 0]
            
    #         # Clean up
    #         interpolated_tensor.grad = None
    #         handle.remove()
        
    #     # Average the gradients
    #     average_gradient = accumulated_gradients / num_steps
        
    #     # Calculate attribution: (original - baseline) * average_gradient
    #     attribution = (original_activation - baseline)[0, 0, neuron_idx] * average_gradient[neuron_idx]
        
    #     return attribution.item()
    def fast_neuron_attribution(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        target_idx: int,
        layer_name: str,
        token_pos: int = -1
    ) -> torch.Tensor:
        """
        Fast neuron attribution using gradient * activation.
        Returns a vector of size [intermediate_dim].
        """

        self.model.zero_grad()
        outputs = self.model(input_ids, attention_mask)

        target_logit = outputs.logits[0, token_pos, target_idx]
        target_logit.backward(retain_graph=True)

        act = self.activations[layer_name]              # [B, T, D]
        grad = act.grad                                 # same shape

        # Aggregate over batch + token
        score = torch.abs(act * grad).mean(dim=(0, 1))  # [D]
        
        return score.detach()

    
    def edit_neurons(self, neurons: List[Tuple[int, str, int]], method: str = "zero"):
        """
        Edit identified privacy neurons to reduce information leakage.
        
        Args:
            neurons: List of (layer_idx, proj_type, neuron_idx) tuples
            method: Editing method ("zero", "random", or "mean")
            
        Returns:
            Self (for method chaining)
        """
        with torch.no_grad():
            for layer_idx, proj_type, neuron_idx in neurons:
                # Get the layer
                layer = self.model.model.layers[layer_idx]
                
                # Select the appropriate projection based on type
                if proj_type == "gate":
                    projection = layer.mlp.gate_proj
                elif proj_type == "up":
                    projection = layer.mlp.up_proj
                else:
                    raise ValueError(f"Unknown projection type: {proj_type}")
                
                # Apply the specified editing method
                if method == "zero":
                    # Set weights to zero
                    projection.weight[:, neuron_idx] = 0
                elif method == "random":
                    # Set weights to small random values
                    projection.weight[:, neuron_idx] = torch.randn_like(
                        projection.weight[:, neuron_idx]
                    ) * 0.01
                elif method == "mean":
                    # Set weights to the mean of all weights in this projection
                    mean_weight = projection.weight.mean(dim=1, keepdim=True)
                    projection.weight[:, neuron_idx] = mean_weight[:, 0]
                else:
                    raise ValueError(f"Unknown editing method: {method}")
        
        return self
        
    def save_pretrained(self, output_dir: str):
        """
        Save the model and tokenizer to the specified directory.
        
        Args:
            output_dir: Directory to save the model and tokenizer
        """
        os.makedirs(output_dir, exist_ok=True)
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        print(f"Model and tokenizer saved to {output_dir}")