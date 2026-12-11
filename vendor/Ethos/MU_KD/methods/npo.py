import copy
import torch
import torch.nn.functional as F
from transformers import Trainer
from torch.utils.data import Dataset, SequentialSampler
from typing import Dict, Optional, Sequence
import inspect

class NPOTrainer(Trainer):
    """
    Negative Preference Optimization (NPO) trainer.

    - Forget set: preference loss vs reference model
    - Retain set: NLL or KL regularization
    """

    def __init__(
        self,
        *args,
        beta: float = 1.0,
        gamma: float = 1.0,
        alpha: float = 1.0,
        retain_loss_type: str = "NLL",  # or "KL"
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.beta = beta
        self.gamma = gamma
        self.alpha = alpha
        self.retain_loss_type = retain_loss_type

        # Reference model (frozen snapshot)
        self.ref_model = self._prepare_ref_model(self.model)

    def _prepare_ref_model(self, model):
        ref_model = copy.deepcopy(model)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        return ref_model.to(model.device)

    # -----------------------------
    # Core losses
    # -----------------------------

    def _batch_nll(self, model, inputs):
        """
        Returns per-example negative log-likelihood.
        """
        outputs = model(**inputs)
        return outputs.loss, outputs

    def _compute_dpo_forget_loss(self, forget_inputs):
        """
        NPO forget loss = DPO-style loss with only a 'lose' sample.
        """
        model_loss, model_outputs = self._batch_nll(self.model, forget_inputs)

        with torch.no_grad():
            ref_loss, _ = self._batch_nll(self.ref_model, forget_inputs)

        # log p_theta - log p_ref
        log_ratio = -(model_loss - ref_loss)

        # DPO-style objective (no winner)
        loss = -2.0 / self.beta * F.logsigmoid(-self.beta * log_ratio)
        return loss.mean(), model_outputs

    def _compute_retain_loss(self, retain_inputs):
        """
        Retain loss: either CE/NLL or KL to reference.
        """
        outputs = self.model(**retain_inputs)

        if self.retain_loss_type == "NLL":
            return outputs.loss

        elif self.retain_loss_type == "KL":
            with torch.no_grad():
                ref_outputs = self.ref_model(**retain_inputs)

            log_p = F.log_softmax(outputs.logits, dim=-1)
            log_q = F.log_softmax(ref_outputs.logits, dim=-1)

            kl = F.kl_div(log_p, log_q, log_target=True, reduction="batchmean")
            return kl

        else:
            raise ValueError(f"Unknown retain_loss_type: {self.retain_loss_type}")

    # -----------------------------
    # Trainer API
    # -----------------------------

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if "factor" not in inputs.keys():
            # fallback to normal Trainer behavior
            print("factor not found in input.keys():", inputs.keys())
            return super().compute_loss(model, inputs, return_outputs)

        factors = inputs.pop("factor")

        # ===== Split forget/retain by factor =====
        forget_inputs = {k: v[factors == -1] for k, v in inputs.items()}
        retain_inputs = {k: v[factors != -1] for k, v in inputs.items()}

        if len(forget_inputs.get("input_ids", [])) > 0:
            forget_loss, forget_outputs = self._compute_dpo_forget_loss(forget_inputs)
        else: 
            forget_loss = 0.0
        
        if retain_inputs["input_ids"].size(0) > 0:
            retain_loss = self._compute_retain_loss(retain_inputs)
        else:
            retain_loss = 0.0
            
        loss = self.gamma * forget_loss + self.alpha * retain_loss

        # self.log({
        #     "forget_loss": forget_loss.item(),
        #     "retain_loss": retain_loss.item(),
        #     "total_loss": loss.item(),
        # })

        return (loss, forget_outputs) if return_outputs else loss
    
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