import copy
import torch
import torch.nn.functional as F
from transformers import Trainer
from torch.utils.data import Dataset, SequentialSampler
from typing import Dict, Optional, Sequence
import inspect
import random

class SKUTrainer(Trainer):
    """
    Selective Knowledge negation Unlearning (SKU) trainer for Stage 1: Harmful Knowledge Acquisition.

    - Forget set: L_GD (guided distortion: get_answer_loss with 'gd') + L_RD (get_rand_ans_loss)
    - Retain set: L_PD (compute_reverse_kl for ascent)

    After training, use TaskVector for Stage 2 negation.
    """

    def __init__(
        self,
        *args,
        pretrained_model,
        epsilon1: float = 1.0,  # Weight for L_GD
        epsilon2: float = 0.5,  # Weight for L_RD
        epsilon3: float = 0.3,  # Weight for L_PD (ascent)
        k_rd: int = 5,  # Number of random disassociations per sample,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.device = self.accelerator.device
        self.epsilon1 = epsilon1
        self.epsilon2 = epsilon2
        self.epsilon3 = epsilon3
        self.k_rd = k_rd
        
        # Reference model (frozen original for L_PD)
        #self.ref_model = self._prepare_ref_model(self.model)
        self.ref_model = pretrained_model

        # For L_RD: Precompute list of all answers from forget set (assume train_dataset is combined, extract forget answers)
        self.normal_ans = self._extract_normal_ans(self.train_dataset)

    def _prepare_ref_model(self, model):
        ref_model = copy.deepcopy(model)
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)
        return ref_model.to(self.device)

    def _extract_normal_ans(self, dataset):
        """Extract all answer tokens from forget samples (factor == -1)."""
        normal_ans = []
        for item in dataset:
            if item.get("factor", 1) == -1:
                labels = item["labels"]
                # Filter out masked tokens (-100)
                answer_tokens = [tok for tok in labels if tok != -100]
                normal_ans.append(answer_tokens)
        return normal_ans

    def compute_reverse_kl(self, pretrained_model, current_model, batch, device):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        q_logits = current_model(
            input_ids=input_ids,
            attention_mask=attention_mask
        ).logits

        with torch.no_grad():
            p_logits = pretrained_model(
                input_ids=input_ids,
                attention_mask=attention_mask
            ).logits

        # causal shift
        q_logits = q_logits[:, :-1, :]
        p_logits = p_logits[:, :-1, :]
        shift_labels = labels[:, 1:]

        # mask valid prediction tokens
        mask = (shift_labels != -100)

        log_q = F.log_softmax(q_logits, dim=-1)
        log_p = F.log_softmax(p_logits, dim=-1)
        p = log_p.exp()

        # reverse KL: KL(P || Q)
        kl = (p * (log_p - log_q)).sum(-1)

        kl = kl * mask
        kl = kl.sum(dim=-1) / mask.sum(dim=-1).clamp_min(1)

        return kl.mean()

    def get_answer_loss(self, operation, batch, model, device='cuda'):
        """
        Compute the loss on the answer (i.e. y) part.

        Args:
            operation: either "ga" (gradient ascent) or "gd" (gradient descent).
            batch: A batch of data.
            model: The unlearned model.
            device: GPU device.

        Returns:
           The loss.
        """
        assert operation in ["ga", "gd"], "Operation must be either GA or GD."
        input_ids, attention_mask, labels = (
            batch["input_ids"].to(device),
            batch["attention_mask"].to(device),
            batch["labels"].to(device),
        )
        outputs = model(input_ids, attention_mask=attention_mask)

        # Shift one to predict next token.
        shift_logits = outputs.logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        # print("shift_logits.shape:", shift_logits.shape)
        # print("shift_labels.shape:", shift_labels.shape)
        # Use -100 mask to focus on answer part (non-masked positions)
        mask = (shift_labels != -100).float()  # 1 for answer tokens, 0 for masked/question

        loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
        position_loss = loss_fct(
            shift_logits.reshape(-1, shift_logits.size(-1)),
            shift_labels.reshape(-1)
        )

        if operation == "ga":  # Negative the direction for GA.
            position_loss = -position_loss

        # Apply mask and average
        masked_loss = position_loss * mask.view(-1)
        loss = masked_loss.sum() / mask.sum() if mask.sum() > 0 else 0.0

        return loss

    def get_rand_ans_loss(self, bad_batch, model, K=5, device="cuda"):
        """
        Compute the loss of the random mismatch by directly sampling answers from normal_ans.

        Args:
            bad_batch: A batch of forgetting data.
            model: The unlearned model.
            K: How many random answers sampled per forgetting sample.
            device: GPU device.

        Returns:
            The random mismatch loss.
        """
        bad_input_ids = bad_batch["input_ids"].to(device)
        bad_attention_mask = bad_batch["attention_mask"].to(device)
        batch_size = bad_input_ids.size(0)
        L_RD = 0.0

        for batch_idx in range(batch_size):
            # Sample K random answers
            rand_ans_samples = random.sample(self.normal_ans, k=K)

            for rand_ans in rand_ans_samples:
                # Clone input_ids to construct labels
                labels = bad_input_ids[batch_idx].clone()

                # Replace answer tokens (positions != -100) with random answer
                answer_positions = (labels != -100).nonzero(as_tuple=True)[0]
                for i, pos in enumerate(answer_positions):
                    if i < len(rand_ans):
                        labels[pos] = rand_ans[i]
                    else:
                        labels[pos] = -100  # truncate if random answer is shorter

                loss_rd = self.get_answer_loss(
                    "gd",
                    {
                        "input_ids": bad_input_ids[batch_idx].unsqueeze(0),
                        "attention_mask": bad_attention_mask[batch_idx].unsqueeze(0),
                        "labels": labels.unsqueeze(0)
                    },
                    model,
                    device
                )

                L_RD += loss_rd / (batch_size * K)

        return L_RD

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
        # Assume factor == -1 for forget, else for retain
        forget_inputs = {k: v[factors == -1] for k, v in inputs.items() if v[factors == -1].numel() > 0}
        retain_inputs = {k: v[factors != -1] for k, v in inputs.items() if v[factors != -1].numel() > 0}

        device = self.device

        # L_GD and L_RD on forget
        L_GD = 0.0
        L_RD = 0.0
        outputs = None
        if len(forget_inputs) > 0 and forget_inputs['input_ids'].size(0) > 0:
            # L_GD: get_answer_loss with 'gd'
            L_GD = self.get_answer_loss('gd', forget_inputs, model, device)
           
            # L_RD: get_rand_ans_loss
            L_RD = self.get_rand_ans_loss(forget_inputs, model, K=self.k_rd, device=device)

        # L_PD on retain: compute_reverse_kl
        L_PD = 0.0
        if len(retain_inputs) > 0 and retain_inputs['input_ids'].size(0) > 0:
            L_PD = self.compute_reverse_kl(self.ref_model, model, retain_inputs, device)

        # Combined loss: Descent on GD/RD, ascent on PD (note: compute_reverse_kl already has negative for ascent)
        loss = self.epsilon1 * L_GD + self.epsilon2 * L_RD + self.epsilon3 * L_PD

        # Optional: Log losses
        # self.log({"L_GD": L_GD.item(), "L_RD": L_RD.item(), "L_PD": L_PD.item(), "total_loss": loss.item()})
        return (loss, outputs) if return_outputs else loss

    def _get_train_sampler(self, dataset) -> Optional[torch.utils.data.Sampler]:
        # Use SequentialSampler instead of the default RandomSampler
        return SequentialSampler(dataset)
   
    def _set_signature_columns_if_needed(self):
        if self._signature_columns is None:
            signature = inspect.signature(self.model.forward)
            self._signature_columns = list(signature.parameters.keys())
            self._signature_columns += list(set(["label", "label_ids"] + self.label_names))
            self._signature_columns += ['factor'] 