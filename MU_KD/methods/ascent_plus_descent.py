import torch
from transformers import Trainer, DataCollatorWithPadding
from torch.utils.data import Dataset, SequentialSampler
from typing import Dict, Optional, Sequence
import inspect


class AscentPlusDescentTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if "factor" not in inputs:
            print("no 'factor' found in batch")
            return super().compute_loss(model, inputs, return_outputs)

        factors = inputs.pop("factor")

        # split batch
        forget_mask = factors == -1
        retain_mask = factors == 1

        loss_forget = 0.0
        loss_retain = 0.0
        outputs = None

        # ===== forget: gradient ASCENT =====
        if forget_mask.any():
            forget_inputs = {k: v[forget_mask] for k, v in inputs.items()}
            forget_outputs = model(**forget_inputs)
            loss_forget = forget_outputs.loss
            outputs = forget_outputs

        # ===== retain: gradient DESCENT =====
        if retain_mask.any():
            retain_inputs = {k: v[retain_mask] for k, v in inputs.items()}
            retain_outputs = model(**retain_inputs)
            loss_retain = retain_outputs.loss
            outputs = retain_outputs

        # ascent + descent
        loss = loss_retain - loss_forget

        return (loss, outputs) if return_outputs else loss
    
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


class AscentPlusDescentDataCollator(DataCollatorWithPadding):
    def __call__(self, features):
        batch = super().__call__(features)
        # print([f["factor"] for f in features])
        if "factor" in features[0].keys():
            batch["factor"] = torch.tensor([f["factor"] for f in features])
        return batch