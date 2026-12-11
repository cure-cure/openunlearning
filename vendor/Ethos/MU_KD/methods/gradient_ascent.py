import torch
from torch import nn
from transformers import Trainer
from typing import Dict, Union, Any

class GradientAscentTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        loss = super().compute_loss(model, inputs, return_outputs)
        return -loss

