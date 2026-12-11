import copy
import torch
import torch.nn.functional as F
from transformers import Trainer, TrainerCallback
from torch.utils.data import Dataset, SequentialSampler
from typing import Dict, Optional, Sequence
import inspect

class PDUTrainer(Trainer):
    """
    Primal-Dual Unlearning (PDU) trainer.

    - Forget set: maxLogit - meanLogit squared
    - Retain set: NLL or KL regularization
    - Primal-dual: retain preference updated dynamically
    """

    def __init__(
        self,
        *args,
        retain_loss_eps: float = 0.0,
        primal_dual: bool = False,
        dual_step_size: float = 1.0,
        dual_update_upon: str = "step",  # 'step' or 'epoch'
        dual_warmup_epochs: int = 0,
        gamma: float = 1.0,
        alpha: float = 1.0,
        retain_loss_type: str = "NLL",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.gamma = gamma
        self.alpha = alpha
        self.retain_loss_eps = retain_loss_eps
        self.primal_dual = primal_dual
        self.dual_step_size = dual_step_size
        self.dual_update_upon = dual_update_upon
        self.can_update = dual_warmup_epochs == 0
        self.retain_loss_type = retain_loss_type

        # retain preference / dual variable
        self.preferences = [self.gamma, self.alpha]

        if self.primal_dual:
            self.add_callback(DualOptimizationCallback(self, dual_update_upon, dual_warmup_epochs))

        # frozen reference for KL if needed
        if retain_loss_type == "KL":
            self.ref_model = self._prepare_ref_model(self.model)
        else:
            self.ref_model = None

    def _prepare_ref_model(self, model):
        ref_model = copy.deepcopy(model)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        return ref_model.to(model.device)

    # -----------------------------
    # Core losses
    # -----------------------------
    def _compute_forget_loss(self, forget_inputs):
        """
        Forget loss: maxLogit - meanLogit squared
        """
        outputs = self.model(**forget_inputs)
        logits = outputs.logits
        logits = logits.reshape(-1, logits.size(-1))
        maxLogits = logits.max(dim=-1)[0]
        averageLogits = logits.mean(dim=-1)
        forget_loss = (maxLogits - averageLogits) ** 2

        mask = (forget_inputs["labels"] != -100).reshape(-1)
        forget_loss = (forget_loss * mask).sum() / mask.sum()
        return forget_loss, outputs

    def _compute_retain_loss(self, retain_inputs):
        """
        Retain loss: NLL or KL
        """
        outputs = self.model(**retain_inputs)

        if self.retain_loss_type == "NLL":
            retain_loss = outputs.loss
        elif self.retain_loss_type == "KL":
            with torch.no_grad():
                ref_outputs = self.ref_model(**retain_inputs)
            log_p = F.log_softmax(outputs.logits, dim=-1)
            log_q = F.log_softmax(ref_outputs.logits, dim=-1)
            retain_loss = F.kl_div(log_p, log_q, log_target=True, reduction="batchmean")
        else:
            raise ValueError(f"Unknown retain_loss_type: {self.retain_loss_type}")

        # shift by epsilon
        # print("retain loss: ", retain_loss)
        retain_loss = retain_loss - self.retain_loss_eps
        return retain_loss

    def enable_updates(self):
        self.can_update = True

    def final_loss_value(self, forget_loss, retain_loss):
        """
        Weighted sum + update dual variable if needed
        """
        loss = self.preferences[0] * forget_loss + self.preferences[1] * retain_loss

        # dual update per step
        if self.primal_dual and self.can_update and self.dual_update_upon == "step":
            #print("alpha: ", self.preferences[1] + self.dual_step_size * retain_loss.item())
            self.preferences[1] = max(
                0, self.preferences[1] + self.dual_step_size * retain_loss.item()
            )

        # self.log({
        #     "forget_loss": forget_loss.item(),
        #     "retain_loss": retain_loss.item(),
        #     "retain_preference": self.preferences[1] if self.primal_dual else None,
        #     "total_loss": loss.item(),
        # })

        return loss

    # -----------------------------
    # Trainer API
    # -----------------------------
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if "factor" not in inputs:
            print("no factor")
            return super().compute_loss(model, inputs, return_outputs)

        factors = inputs.pop("factor")
        forget_inputs = {k: v[factors == -1] for k, v in inputs.items()}
        retain_inputs = {k: v[factors != -1] for k, v in inputs.items()}

        # compute forget loss if non-empty
        if forget_inputs.get("input_ids", torch.tensor([])).size(0) > 0:
            forget_loss, forget_outputs = self._compute_forget_loss(forget_inputs)
        else:
            forget_loss = torch.tensor(0.0, device=model.device)
            forget_outputs = None

        # compute retain loss if non-empty
        if retain_inputs.get("input_ids", torch.tensor([])).size(0) > 0:
            retain_loss = self._compute_retain_loss(retain_inputs)
        else:
            retain_loss = torch.tensor(0.0, device=model.device)

        loss = self.final_loss_value(forget_loss, retain_loss)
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


class DualOptimizationCallback(TrainerCallback):
    """
    Update dual variable (retain preference) per epoch
    """
    def __init__(self, trainer, dual_update_upon, dual_warmup_epochs=0):
        self.trainer = trainer
        self.dual_update_upon = dual_update_upon
        self.dual_warmup_epochs = dual_warmup_epochs

    def on_epoch_end(self, args, state, control, **kwargs):
        if state.epoch >= self.dual_warmup_epochs:
            self.trainer.can_update = True
            if self.dual_update_upon == "epoch":
                # recompute retain loss over full dataset
                dataloader = self.trainer.get_train_dataloader()
                self.trainer.model.eval()
                total_loss = 0.0
                n_batches = 0
                for inputs in dataloader:
                    retain_inputs = inputs.get("retain", None)
                    if retain_inputs:
                        retain_inputs = {
                            "input_ids": retain_inputs["input_ids"],
                            "attention_mask": retain_inputs["attention_mask"],
                            "labels": retain_inputs["labels"],
                        }
                        retain_loss = self.trainer._compute_retain_loss(retain_inputs)
                        total_loss += retain_loss.item()
                        n_batches += 1
                avg_loss = total_loss / max(1, n_batches)
                self.trainer.preferences[1] = max(
                    0, self.trainer.preferences[1] + self.trainer.dual_step_size * avg_loss
                )
                self.trainer.log({"retain_preference": self.trainer.preferences[1]})
    
