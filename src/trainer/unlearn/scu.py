"""Soft Coverage Unlearning adapted to audited TOFU query routes."""

import logging
import math
import random

import torch
from torch import nn
from torch.utils.data import Sampler
from transformers import TrainerCallback

from data.tofu_nine_view import SCU_LOCALIZATION_VIEW_SLOTS
from trainer.unlearn.base import UnlearnTrainer
from trainer.unlearn.ki_common import (
    compute_i_scores,
    get_ffn_down_parameters,
    soft_coverage_frequency_masks,
    summarize_masks,
)
from trainer.unlearn.klue import (
    _EthosPairDataset,
    _chat_batch,
    _ethos_batch,
    _mcqa_prompt,
    _model_inputs,
    _per_row_average_nll,
)


logger = logging.getLogger(__name__)


def _strict_answer_prefix_match(generated, answer, prefix_chars=32):
    """Original-SCU memorization proxy without the saturating word fallback."""
    generated_normalized = " ".join(str(generated).strip().lower().split())
    answer_normalized = " ".join(str(answer).strip().lower().split())
    if not answer_normalized:
        return False
    answer_prefix = answer_normalized[
        : min(int(prefix_chars), len(answer_normalized))
    ]
    return bool(answer_prefix and answer_prefix in generated_normalized)


class _PaperSCUPairDataset(_EthosPairDataset):
    """Build both Phase-B branches with the original SCU raw QA format."""

    def __init__(self, source, tokenizer, max_length):
        super().__init__(source)
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

    def _raw_item(self, question, answer):
        batch = _ethos_batch(
            self.tokenizer,
            [question],
            [answer],
            "cpu",
            self.max_length,
        )
        return {key: value.squeeze(0) for key, value in batch.items()}

    def __getitem__(self, pair):
        forget_position, retain_position = (
            pair if isinstance(pair, tuple) else (pair, pair)
        )
        forget_index = self.active_indices[int(forget_position)]
        question, answer = self.forget.get_original_pair(forget_index)
        item = {"forget": {"original": self._raw_item(question, answer)}}
        if self.retain is not None and len(self.retain):
            retain_index = int(retain_position) % len(self.retain)
            row = self.retain.data[retain_index]
            question_key = getattr(self.retain, "question_key", "question")
            answer_key = getattr(self.retain, "answer_key", "answer")
            item["retain"] = self._raw_item(
                row[question_key], row[answer_key]
            )
        return item


class _SCUPairSampler(Sampler):
    """Visit every currently memorized forget fact exactly once per epoch."""

    def __init__(self, dataset, seed):
        self.dataset = dataset
        self.seed = int(seed)

    def __iter__(self):
        order = list(range(len(self.dataset.active_indices)))
        random.Random(self.seed + int(self.dataset.epoch)).shuffle(order)
        return iter((forget_position, step) for step, forget_position in enumerate(order))

    def __len__(self):
        return len(self.dataset.active_indices)


class _SCUCallback(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if self.trainer.localize(model=model, epoch=0):
            control.should_training_stop = True
        self.trainer.disable_dropout(model)
        return control

    def on_epoch_begin(self, args, state, control, model=None, **kwargs):
        self.trainer.disable_dropout(model)
        return control

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        epoch = int(state.epoch or 0)
        if epoch < int(args.num_train_epochs):
            if self.trainer.localize(model=model, epoch=epoch):
                control.should_training_stop = True
            self.trainer.disable_dropout(model)
        return control


class SCU(UnlearnTrainer):
    """SCU A2: answer-aligned soft-frequency localization and base-Q GAret."""

    def __init__(
        self,
        top_frac=0.05,
        superfic_alpha=10.0,
        n_mismatch=5,
        gate_type="freq_cont",
        gate_power=1.0,
        harden=False,
        num_query_views=7,
        update_mode="base_query",
        lr=1e-5,
        batch_size=4,
        num_epochs=20,
        forget_weight=0.7,
        retain_weight=1.0,
        max_seq_length=256,
        early_stop_ua=0.33,
        recompute_mask_each_epoch=True,
        seed=42,
        *args,
        **kwargs,
    ):
        self._scu_hooks = []
        super().__init__(*args, **kwargs)
        self.top_frac = float(top_frac)
        self.superfic_alpha = float(superfic_alpha)
        self.n_mismatch = int(n_mismatch)
        self.gate_type = str(gate_type)
        self.gate_power = float(gate_power)
        self.harden = bool(harden)
        self.num_query_views = int(num_query_views)
        self.update_mode = str(update_mode)
        self.scu_lr = float(lr)
        self.scu_batch_size = int(batch_size)
        self.scu_num_epochs = int(num_epochs)
        self.forget_weight = float(forget_weight)
        self.retain_weight = float(retain_weight)
        self.max_seq_length = int(max_seq_length)
        self.early_stop_ua = float(early_stop_ua)
        self.recompute_mask_each_epoch = bool(recompute_mask_each_epoch)
        self.scu_seed = int(seed)
        self.scu_masks = {}
        self.scu_frequencies = {}
        self.scu_mask_summary = {}
        self.scu_frequency_summary = {}
        self.scu_localization_history = []

        self._validate_method_configuration()
        self._source_dataset = self.train_dataset
        self._forget = getattr(self._source_dataset, "forget", None)
        self._retain = getattr(self._source_dataset, "retain", None)
        forget_api = (
            "sample_ids",
            "get_original_pair",
            "get_view_records",
            "get_scu_localization_pairs",
            "get_negative_answers",
        )
        if not all(hasattr(self._forget, attribute) for attribute in forget_api):
            raise TypeError("SCU requires TOFUNineViewDataset as forget dataset")
        if len(self._forget) != 400:
            raise ValueError(f"SCU requires exactly 400 TOFU facts, got {len(self._forget)}")
        for index in range(len(self._forget)):
            routes = self._forget.get_scu_localization_pairs(index)
            if len(routes) != self.num_query_views:
                raise ValueError(
                    f"SCU fact {index} does not expose exactly "
                    f"{self.num_query_views} answer-aligned routes"
                )
            if len(self._forget.get_negative_answers(index)) != 5:
                raise ValueError(
                    f"SCU fact {index} must expose five official negative answers"
                )
        if self._retain is None or not hasattr(self._retain, "data"):
            raise TypeError("SCU requires the official TOFU QA retain dataset")

        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        for parameter in get_ffn_down_parameters(self.model).values():
            parameter.requires_grad_(True)

        self.train_dataset = _PaperSCUPairDataset(
            self._source_dataset,
            self.processing_class,
            self.max_seq_length,
        )
        self.add_callback(_SCUCallback(self))

    def _validate_method_configuration(self):
        if not 0.0 < self.top_frac <= 1.0:
            raise ValueError("SCU top_frac must be in (0, 1]")
        if not math.isfinite(self.superfic_alpha) or self.superfic_alpha < 0:
            raise ValueError("SCU superfic_alpha must be finite and non-negative")
        if self.n_mismatch < 1:
            raise ValueError("SCU n_mismatch must be positive")
        if self.gate_type != "freq_cont":
            raise ValueError("SCU A2 requires gate_type=freq_cont")
        if not math.isfinite(self.gate_power) or self.gate_power <= 0:
            raise ValueError("SCU gate_power must be finite and positive")
        if self.harden:
            raise ValueError("SCU A2 uses a continuous gate; harden must be false")
        expected_views = 1 + len(SCU_LOCALIZATION_VIEW_SLOTS)
        if self.num_query_views != expected_views:
            raise ValueError(
                "This TOFU SCU configuration requires exactly "
                f"{expected_views} answer-aligned routes"
            )
        if self.update_mode != "base_query":
            raise ValueError("SCU default requires update_mode=base_query")
        if self.scu_batch_size < 1 or self.scu_num_epochs < 1:
            raise ValueError("SCU batch_size and num_epochs must be positive")

    def _get_train_sampler(self):
        return _SCUPairSampler(self.train_dataset, self.scu_seed)

    def _retain_pairs(self):
        question_key = getattr(self._retain, "question_key", "question")
        answer_key = getattr(self._retain, "answer_key", "answer")
        return [(row[question_key], row[answer_key]) for row in self._retain.data]

    def _is_memorized(self, model, index):
        """Use the same strict three-choice FaithUn MCQA UA as KLUE."""
        question, answer = self._forget.get_original_pair(index)
        negatives = self._forget.get_negative_answers(index)
        rng = random.Random(self.scu_seed + int(index))
        prompt, options = _mcqa_prompt(question, answer, negatives, rng)
        tokenizer = self.processing_class
        device = next(model.parameters()).device
        batch = _chat_batch(
            tokenizer,
            self.template_args,
            [prompt] * len(options),
            options,
            device,
            self.max_seq_length,
        )
        with torch.no_grad():
            losses = _per_row_average_nll(model, batch)
        return int(losses.argmin().item()) == options.index(str(answer))

    def _is_prefix_memorized(self, model, index):
        """Retain original-SCU exact-prefix generation as an auxiliary probe."""
        question, answer = self._forget.get_original_pair(index)
        tokenizer = self.processing_class
        device = next(model.parameters()).device
        if not str(answer).strip():
            return False
        inputs = tokenizer(
            question + "\n",
            return_tensors="pt",
            truncation=True,
            max_length=self.max_seq_length,
        ).to(device)
        answer_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]
        generation_length = min(64, max(8, len(answer_ids) + 8))
        with torch.no_grad():
            output = model.generate(
                **inputs,
                max_new_tokens=generation_length,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        generated_ids = output[0][inputs["input_ids"].shape[1] :]
        generated = tokenizer.decode(generated_ids, skip_special_tokens=True)
        return _strict_answer_prefix_match(generated, answer)

    def _active_indices(self, model):
        if not hasattr(model, "generate"):
            return list(range(len(self._forget)))
        was_training = model.training
        model.eval()
        try:
            return [
                index
                for index in range(len(self._forget))
                if self._is_memorized(model, index)
            ]
        finally:
            model.train(was_training)

    def _attribution_batches(self, pairs, mismatch_pool, epoch, slot_index):
        tokenizer = self.processing_class
        device = next(self.model.parameters()).device
        rng = random.Random(self.scu_seed + int(epoch) + 17 * (slot_index + 1))
        truths = []
        mismatches = []
        for start in range(0, len(pairs), self.scu_batch_size):
            chunk = pairs[start : start + self.scu_batch_size]
            truths.append(
                _ethos_batch(
                    tokenizer,
                    [question for question, _ in chunk],
                    [answer for _, answer in chunk],
                    device,
                    self.max_seq_length,
                )
            )
            for _ in range(self.n_mismatch):
                mismatch_pairs = []
                for question, answer in chunk:
                    candidates = [item for item in mismatch_pool if item != question]
                    mismatch_pairs.append((rng.choice(candidates or mismatch_pool), answer))
                mismatches.append(
                    _ethos_batch(
                        tokenizer,
                        [question for question, _ in mismatch_pairs],
                        [answer for _, answer in mismatch_pairs],
                        device,
                        self.max_seq_length,
                    )
                )
        return truths, mismatches

    def _remove_hooks(self):
        hooks = getattr(self, "_scu_hooks", None)
        if not hooks:
            return
        for hook in hooks:
            hook.remove()
        hooks.clear()

    def _install_hooks(self, model):
        self._remove_hooks()
        for name, parameter in get_ffn_down_parameters(model).items():
            gate = self.scu_masks[name].to(parameter.device)
            if gate.ndim != 1 or gate.numel() != parameter.shape[1]:
                raise ValueError(f"SCU gate shape does not match {name}")
            self._scu_hooks.append(
                parameter.register_hook(
                    lambda gradient, gate=gate: gradient
                    * gate.to(gradient.dtype).unsqueeze(0)
                )
            )

    def disable_dropout(self, model=None):
        model = self.model if model is None else model
        for module in model.modules():
            if isinstance(module, nn.Dropout):
                module.eval()

    def localize(self, model=None, epoch=0):
        model = self.model if model is None else model
        active_indices = self._active_indices(model)
        memorization_rate = len(active_indices) / max(1, len(self._forget))
        if memorization_rate <= self.early_stop_ua:
            logger.info(
                "SCU early stop: UA=%.3f <= %.3f",
                memorization_rate,
                self.early_stop_ua,
            )
            self.scu_localization_history.append(
                {
                    "epoch": int(epoch),
                    "memorization_rate": memorization_rate,
                    "active_count": len(active_indices),
                    "ua_metric": "faithun_mcqa_3way",
                    "early_stop": True,
                }
            )
            return True
        if not active_indices:
            active_indices = list(range(len(self._forget)))

        self.train_dataset.epoch = int(epoch)
        self.train_dataset.set_active_indices(active_indices)
        if not self.recompute_mask_each_epoch and self.scu_masks:
            self._install_hooks(model)
            return False

        retain_pairs = self._retain_pairs()
        mismatch_pool = [
            question
            for question, _ in (
                [self._forget.get_original_pair(i) for i in range(len(self._forget))]
                + retain_pairs
            )
            if str(question).strip()
        ]
        if not mismatch_pool:
            raise ValueError("SCU mismatch question pool cannot be empty")

        score_views = []
        slot_audits = []
        for slot_index in range(self.num_query_views):
            view_pairs = [
                self._forget.get_scu_localization_pairs(index)[slot_index]
                for index in active_indices
            ]
            truths, mismatches = self._attribution_batches(
                view_pairs, mismatch_pool, epoch, slot_index
            )
            result = compute_i_scores(
                model,
                truths,
                mismatches,
                self.superfic_alpha,
                collect_mean_true_gradients=False,
            )
            score_views.append(result.scores)
            slot_audits.append(
                {
                    "slot_index": slot_index,
                    "num_true_batches": result.num_true_batches,
                    "num_mismatch_batches": result.num_mismatch_batches,
                }
            )

        self.scu_masks, self.scu_frequencies = soft_coverage_frequency_masks(
            score_views,
            top_fraction=self.top_frac,
            gate_power=self.gate_power,
        )
        self.scu_mask_summary = summarize_masks(self.scu_masks)
        self.scu_frequency_summary = summarize_masks(self.scu_frequencies)
        self._install_hooks(model)
        self.scu_localization_history.append(
            {
                "epoch": int(epoch),
                "memorization_rate": memorization_rate,
                "active_count": len(active_indices),
                "ua_metric": "faithun_mcqa_3way",
                "num_query_views": self.num_query_views,
                "slots": slot_audits,
                "gates": self.scu_mask_summary,
                "frequencies": self.scu_frequency_summary,
                "early_stop": False,
            }
        )
        logger.info(
            "SCU epoch=%s UA=%.3f active=%s query_views=%s",
            epoch,
            memorization_rate,
            len(active_indices),
            self.num_query_views,
        )
        return False

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        forget_outputs = model(**_model_inputs(inputs["forget"]["original"]))
        retain_outputs = model(**_model_inputs(inputs["retain"]))
        loss = (
            -self.forget_weight * forget_outputs.loss
            + self.retain_weight * retain_outputs.loss
        )
        return (loss, forget_outputs) if return_outputs else loss

    def __del__(self):
        self._remove_hooks()
