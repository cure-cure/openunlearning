import os
import token
import transformers
from transformers import (
    CONFIG_MAPPING,
    MODEL_FOR_CAUSAL_LM_MAPPING,
    AutoConfig,
    AutoModelForCausalLM,
    AutoTokenizer,
    HfArgumentParser,
    Trainer,
    TrainingArguments,
    default_data_collator,
    is_torch_tpu_available,
    set_seed,
)
from transformers.utils import logging
from transformers.modeling_utils import unwrap_model
from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union
from datasets import load_from_disk, concatenate_datasets
from dataclasses import dataclass, field
import math
import numpy as np

logger = logging.get_logger(__name__)


@dataclass
class UnlearningArguments(TrainingArguments):
    do_unlearn: bool = field(default=False, metadata={
                             "help": "Whether to run unlearning."})
    do_unlearn_eval: bool = field(default=False, metadata={
                                  "help": "Whether to run unlearning eval."})
    unlearn_method: str = field(default="retrain", metadata={
                                "help": "The method used to perform unlearning."})
    random_label: bool = field(
        default=False, metadata={"help": "Whether to use completely random."}
    )
    adversarial_label: bool = field(
        default=False, metadata={"help": "Whether to use adversarial label."}
    )
    top_k: int = field(
        default=1, metadata={"help": "top k sample to generate random label"}
    )
    top_p: float = field(
        default=1.0, metadata={"help": "top p sample to generate random label"}
    )
    use_soft_labels: bool = field(
        default=False,
        metadata={"help": "Whether to use soft labels for training."}
    )
    rm_groundtruth: bool=field(
        default=False,
        metadata={"help": "Whether to remove ground truth when sampling random labels."}
    )
    unlearned_model_name_or_path: str =field(
        default = None,
        metadata={"help": "The unlearned model."}
    )
    domain: str =field(
        default = None,
        metadata={"help": "The unlearned domain."}
    )
    general: bool=field(
        default=False,
        metadata={"help": "Whether to use the general data when combining gradient ascent with descent or KL-divergence. \
            Default to False which means to use the in-distribution data"}
    )

    domain: str = field(
        default=None,
        metadata={"help": "The domain to unlearn"}
    )
    use_wandb: bool = field(
        default=True,
        metadata={"help": "Whether to use wandb logging"}
    )
    wandb_project: str = field(
        default="LLMUnlearn",
        metadata={"help": "W&B project name"}
    )
    wandb_run_group: str = field(
        default="unlearning",
        metadata={"help": "W&B group name"}
    )
    wandb_run_name: Optional[str] = field(
        default=None,
        metadata={"help": "W&B run name. If not provided, will be auto-generated."}
    )
    
    # Fields that will be set from training args
    unlearn_method: Optional[str] = field(
        default=None,
        metadata={"help": "Method used for unlearning"}
    )
    domain: Optional[str] = field(
        default=None,
        metadata={"help": "Domain to unlearn"}
    )
    use_lora: Optional[bool] = field(
        default=False,
        metadata={"help": "Whether to use LoRA"}
    )
    lora_target: Optional[str] = field(
        default="all",
        metadata={"help": "Target modules for LoRA"}
    )
    lora_rank: Optional[int] = field(
        default=8,
        metadata={"help": "LoRA rank"}
    )
    
