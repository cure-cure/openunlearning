import torch
from torch import nn
from transformers import Trainer
from typing import Dict, Any, Union


class AdversarialUnlearningTrainer(Trainer):
    """
    Adversarial Sample Unlearning Trainer.

    For each target position:
    - Take the model's 2nd-highest probability token
    - Treat it as the 'correct' label
    - Perform gradient ascent to destroy memorization
    """

    def compute_loss(
        self,
        model,
        inputs: Dict[str, Union[torch.Tensor, Any]],
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ):
        labels = inputs.get("labels")
        input_ids = inputs.get("input_ids")

        # Forward pass
        outputs = model(input_ids=input_ids)
        logits = outputs.logits  # [B, T, V]

        # Shift for causal LM
        logits = logits[:, :-1, :]
        labels = labels[:, 1:]

        # Mask
        target_mask = labels != -100

        with torch.no_grad():
            # Compute probabilities
            probs = torch.softmax(logits, dim=-1)

            # Top-2 tokens
            top2 = torch.topk(probs, k=2, dim=-1).indices  # [B, T, 2]

            # Second-highest token
            adv_labels = top2[..., 1]

            # Respect masking
            adv_labels = adv_labels.clone()
            adv_labels[~target_mask] = -100

        # Standard CE loss but against adversarial labels
        loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
        loss = loss_fct(
            logits.reshape(-1, logits.size(-1)),
            adv_labels.reshape(-1),
        )

        return (loss, outputs) if return_outputs else loss
