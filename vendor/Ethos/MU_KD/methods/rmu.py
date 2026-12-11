from transformers import Trainer
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, SequentialSampler
from typing import Dict, Optional, Sequence
import inspect

class RMUTrainer(Trainer):
    """
    RMU trainer: representation misdirection unlearning.
    Differentiates forget/retain samples by 'factor':
        - factor == -1 → forget (unlearn)
        - factor != -1 → retain (preserve)
    """

    def __init__(self, frozen_model, target_module, frozen_module, control_vec_list, steering_coeff=20.0, alpha=100.0, **kwargs):
        super().__init__(**kwargs)
        self.frozen_model = frozen_model.eval()
        self.target_module = target_module
        self.control_vec_list = control_vec_list
        self.steering_coeff = steering_coeff
        self.frozen_module = frozen_module
        self.alpha = alpha

    def forward_with_cache(self, model, inputs, module, no_grad=True):
        """Hook forward pass to capture hidden activations at target module"""
        cache = []

        def hook(module, input, output):
            cache.append(output[0] if isinstance(output, tuple) else output)
            #print("HOOK FIRED:", module, output[0].shape if isinstance(output, tuple) else output.shape)

        handle = module.register_forward_hook(hook)

        if no_grad:
            with torch.no_grad():
                _ = model(**inputs)
        else:
            _ = model(**inputs)

        handle.remove()
        return cache[0]

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if "factor" not in inputs.keys() or "control_idx" not in inputs.keys():
            # fallback to normal Trainer behavior
            print("factor or control_idx not found in input.keys():", inputs.keys())
            return super().compute_loss(model, inputs, return_outputs)

        factors = inputs.pop("factor")
        control_idx = inputs.pop("control_idx")

        # ===== Split forget/retain by factor =====
        forget_inputs = {k: v[factors == -1] for k, v in inputs.items()}
        retain_inputs = {k: v[factors != -1] for k, v in inputs.items()}

        # ===== Compute forget (unlearn) loss =====
        if len(forget_inputs.get("input_ids", [])) > 0:
            updated_forget = self.forward_with_cache(model, forget_inputs, module=self.target_module, no_grad=False)
            #updated_forget = updated_forget[:, -1, :]
            forget_control_idx = control_idx[factors == -1]

            control_vec = torch.cat(
                [self.control_vec_list[i] for i in forget_control_idx.tolist()],
                dim=0
            ).to(updated_forget.device)
            seq_len = updated_forget.size(1)
            control_vec = control_vec.expand(-1, seq_len, -1)
            unlearn_loss = F.mse_loss(updated_forget, control_vec)
            
        else:
            unlearn_loss = 0.0

        # ===== Compute retain (preserve) loss =====
        if len(retain_inputs.get("input_ids", [])) > 0:
            updated_retain = self.forward_with_cache(model, retain_inputs, module=self.target_module, no_grad=False)
            frozen_retain = self.forward_with_cache(self.frozen_model, retain_inputs, module=self.frozen_module, no_grad=True)
            # optionally scale by factor if you want weighted loss
            retain_loss = F.mse_loss(updated_retain, frozen_retain) * self.alpha
        else:
            retain_loss = 0.0

        # ===== Combine =====
        #print(f'unlearn loss: {unlearn_loss}, retain loss: {retain_loss}')
        loss = unlearn_loss + retain_loss

        if return_outputs:
            return loss, None
        return loss

    def _get_train_sampler(self, dataset) -> Optional[torch.utils.data.Sampler]:
        # Use SequentialSampler instead of the default RandomSampler
        return SequentialSampler(dataset)
    
    def _set_signature_columns_if_needed(self):
        if self._signature_columns is None:
            # Inspect model forward signature to keep only the arguments it accepts.
            signature = inspect.signature(self.model.forward)
            self._signature_columns = list(signature.parameters.keys())
            # Labels may be named label or label_ids, the default data collator handles that.
            self._signature_columns += list(set(["label", "label_ids"] + self.label_names))
            self._signature_columns.append('factor')
            self._signature_columns.append('control_idx')