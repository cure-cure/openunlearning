import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import Trainer
from torch.utils.data import Dataset, SequentialSampler
from typing import Dict, Optional, Sequence
import inspect

class UNDIALTrainer(Trainer):
    """
    UNDIAL Unlearning Trainer

    - Forget set: UNDIAL distribution misdirection loss
    - Retain set: NLL or KL to reference model
    """

    def __init__(
        self,
        *args,
        beta=1.0,
        gamma=1.0,
        alpha=1.0,
        retain_loss_type="NLL",
        is_deepspeed_enabled=False,
        **kwargs
    ):
        super().__init__(*args, **kwargs)

        self.beta = beta
        self.gamma = gamma
        self.alpha = alpha
        self.retain_loss_type = retain_loss_type
        self.is_deepspeed_enabled = is_deepspeed_enabled

        # Reference model is always needed for UNDIAL
        self.ref_model = self._prepare_ref_model(self.model)

    # --------------------------------------------------
    # Reference model
    # --------------------------------------------------
    def _prepare_ref_model(self, model):
        ref_model = copy.deepcopy(model)
        ref_model.eval()

        if self.is_deepspeed_enabled:
            ref_model = self._prepare_deepspeed(ref_model)
        else:
            ref_model = self.accelerator.prepare_model(
                ref_model, evaluation_mode=True
            )

        return ref_model

    # --------------------------------------------------
    # Retain loss
    # --------------------------------------------------
    def compute_retain_loss(self, retain_inputs):
        outputs = self.model(**retain_inputs)

        if self.retain_loss_type == "NLL":
            return outputs.loss

        elif self.retain_loss_type == "KL":
            return self._compute_kl_divergence(retain_inputs)

        else:
            raise NotImplementedError(
                f"{self.retain_loss_type} not supported for retain loss"
            )

    def _compute_kl_divergence(self, inputs):
        student_outputs = self.model(**inputs)
        with torch.no_grad():
            teacher_outputs = self.ref_model(**inputs)

        student_logits = student_outputs.logits[..., :-1, :]
        teacher_logits = teacher_outputs.logits[..., :-1, :]

        student_log_probs = F.log_softmax(student_logits, dim=-1)
        teacher_probs = F.softmax(teacher_logits, dim=-1)

        kl = F.kl_div(
            student_log_probs,
            teacher_probs,
            reduction="batchmean",
        )

        return kl

    # --------------------------------------------------
    # UNDIAL forget loss
    # --------------------------------------------------
    def compute_undial_loss(self, inputs):
        # Student forward
        outputs = self.model(**inputs)
        logits = outputs.logits
        labels = inputs["labels"]

        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        # Teacher forward (frozen)
        with torch.no_grad():
            teacher_logits = self.ref_model(**inputs).logits
        shift_teacher_logits = teacher_logits[..., :-1, :].contiguous()

        # Mask ground-truth tokens
        mask = torch.zeros_like(shift_teacher_logits)
        batch_idx = torch.arange(mask.size(0)).view(-1, 1, 1)
        seq_idx = torch.arange(mask.size(1)).view(1, -1, 1)
        mask[batch_idx, seq_idx, shift_labels.unsqueeze(-1)] = 1.0

        # Misdirect teacher distribution
        pre_softmax = shift_teacher_logits - mask * self.beta
        soft_label = F.softmax(pre_softmax, dim=-1)

        # Cross-entropy with soft targets
        loss = (-soft_label * F.log_softmax(shift_logits, dim=-1)).sum(-1)
        return loss.mean(), outputs

    # --------------------------------------------------
    # Main loss
    # --------------------------------------------------
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None,):

        if "factor" not in inputs:
            print("no factor detected")
            return model(**inputs).loss

        # Extract factor and remove from inputs
        factors = inputs.pop("factor")  

        forget_inputs = {k: v[factors == -1] for k, v in inputs.items()}
        retain_inputs = {k: v[factors != -1] for k, v in inputs.items()}

        total_loss = 0.0
        forget_outputs = None

        if forget_inputs["input_ids"].size(0) > 0:
            forget_loss, forget_outputs = self.compute_undial_loss(forget_inputs)
            total_loss = total_loss + self.gamma * forget_loss

        if retain_inputs["input_ids"].size(0) > 0:
            retain_loss = self.compute_retain_loss(retain_inputs)
            total_loss = total_loss + self.alpha * retain_loss

        return (total_loss, forget_outputs) if return_outputs else total_loss
    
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
