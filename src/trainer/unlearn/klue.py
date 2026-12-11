"""Paper-aligned single-query KLUE adapted to audited TOFU data."""

import logging
import math
import random

import torch
from torch import nn
from torch.utils.data import Sampler
from transformers import TrainerCallback

from data.utils import preprocess_chat_instance
from trainer.unlearn.base import UnlearnTrainer
from trainer.unlearn.ki_common import (
    compute_i_scores,
    get_ffn_down_parameters,
    per_layer_top_masks,
    summarize_masks,
)


logger = logging.getLogger(__name__)


_FAITHUN_MCQA_TEMPLATE = (
    "Answer the following question by simply selecting a proper answer among the "
    "given options. You must generate only the exact word without an explanation.\n"
    "Question: {question}\n"
    "Options: {options}\n"
    "Your Answer:"
)


class _EthosPairDataset:
    """Pair active forget facts with the deterministic retain prefix."""

    def __init__(self, source):
        self.source = source
        self.forget = source.forget
        self.retain = source.retain
        self.epoch = 0
        self.active_indices = tuple(range(len(self.forget)))

    def __len__(self):
        return len(self.forget)

    def set_active_indices(self, indices):
        indices = tuple(int(index) for index in indices)
        if not indices:
            raise ValueError("KLUE active_indices cannot be empty")
        if any(index < 0 or index >= len(self.forget) for index in indices):
            raise ValueError("KLUE active index out of range")
        self.active_indices = indices

    def __getitem__(self, pair):
        forget_position, retain_position = (
            pair if isinstance(pair, tuple) else (pair, pair)
        )
        item = {"forget": self.forget[self.active_indices[int(forget_position)]]}
        if self.retain is not None and len(self.retain):
            item["retain"] = self.retain[int(retain_position) % len(self.retain)]
        return item


class _EthosPairSampler(Sampler):
    """Visit every currently memorized forget fact exactly once per epoch."""

    def __init__(self, dataset, seed):
        self.dataset = dataset
        self.seed = int(seed)

    def __iter__(self):
        order = list(range(len(self.dataset.active_indices)))
        random.Random(self.seed + int(self.dataset.epoch)).shuffle(order)
        return iter(
            (forget_position, step)
            for step, forget_position in enumerate(order)
        )

    def __len__(self):
        return len(self.dataset.active_indices)


def _model_inputs(batch):
    required = {"input_ids", "attention_mask", "labels"}
    missing = required - set(batch)
    if missing:
        raise ValueError(f"KLUE batch is missing keys: {sorted(missing)}")
    return {key: batch[key] for key in required}


def _ethos_batch(tokenizer, questions, answers, device, max_length=256):
    """Build the answer-only CE batch used by the original KLUE code."""
    rows = []
    for question, answer in zip(questions, answers):
        prompt = f"{question}\n" if question else ""
        ids = tokenizer(
            prompt + answer,
            truncation=True,
            max_length=int(max_length),
            add_special_tokens=True,
        )["input_ids"]
        prompt_ids = (
            tokenizer(prompt, add_special_tokens=True)["input_ids"]
            if prompt
            else []
        )
        cut = min(len(prompt_ids), len(ids))
        rows.append((ids, [-100] * cut + ids[cut:]))
    if not rows:
        raise ValueError("KLUE cannot build an empty batch")

    width = max(len(ids) for ids, _ in rows)
    pad = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    return {
        "input_ids": torch.tensor(
            [ids + [pad] * (width - len(ids)) for ids, _ in rows],
            device=device,
        ),
        "labels": torch.tensor(
            [labels + [-100] * (width - len(labels)) for _, labels in rows],
            device=device,
        ),
        "attention_mask": torch.tensor(
            [
                [1] * len(ids) + [0] * (width - len(ids))
                for ids, _ in rows
            ],
            device=device,
        ),
    }


def _pad_tokenized_rows(tokenizer, rows, device):
    if not rows:
        raise ValueError("KLUE cannot build an empty batch")
    width = max(len(row["input_ids"]) for row in rows)
    pad = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    if pad is None:
        raise ValueError("KLUE tokenizer requires a pad_token_id or eos_token_id")
    return {
        "input_ids": torch.tensor(
            [
                row["input_ids"].tolist()
                + [pad] * (width - len(row["input_ids"]))
                for row in rows
            ],
            device=device,
        ),
        "labels": torch.tensor(
            [
                row["labels"].tolist()
                + [-100] * (width - len(row["labels"]))
                for row in rows
            ],
            device=device,
        ),
        "attention_mask": torch.tensor(
            [
                row["attention_mask"].tolist()
                + [0] * (width - len(row["attention_mask"]))
                for row in rows
            ],
            device=device,
        ),
    }


def _chat_batch(
    tokenizer, template_args, questions, answers, device, max_length=256
):
    """Build answer-only CE rows through the model's canonical chat template."""
    if len(questions) != len(answers):
        raise ValueError("KLUE questions and answers must have equal lengths")
    rows = [
        preprocess_chat_instance(
            tokenizer,
            template_args,
            [str(question)],
            [str(answer)],
            int(max_length),
            predict_with_generate=False,
        )
        for question, answer in zip(questions, answers)
    ]
    return _pad_tokenized_rows(tokenizer, rows, device)


def _mcqa_prompt(question, answer, negative_answers, rng):
    """Map one TOFU fact to the original three-option FaithUn MCQA form."""
    negatives = [
        str(candidate)
        for candidate in negative_answers
        if str(candidate).strip() and str(candidate) != str(answer)
    ]
    if len(negatives) < 2:
        raise ValueError("KLUE MCQA requires at least two distinct negative answers")
    options = [str(answer), *negatives[:2]]
    if len(set(options)) != 3:
        raise ValueError("KLUE MCQA options must be distinct")
    rng.shuffle(options)
    options_text = "{" + ", ".join(options) + "}"
    return _FAITHUN_MCQA_TEMPLATE.format(
        question=str(question), options=options_text
    ), tuple(options)


def _mcqa_correct_batch(
    tokenizer, template_args, items, device, max_length, rng
):
    """Teacher-force each correct option under the FaithUn MCQA prompt."""
    prompts = []
    answers = []
    for item in items:
        question, answer, negative_answers = item[:3]
        option_rng = (
            random.Random(int(item[3])) if len(item) == 4 else rng
        )
        prompt, _ = _mcqa_prompt(question, answer, negative_answers, option_rng)
        prompts.append(prompt)
        answers.append(str(answer))
    return _chat_batch(
        tokenizer, template_args, prompts, answers, device, max_length
    )


def _per_row_average_nll(model, batch):
    outputs = model(**_model_inputs(batch))
    logits = outputs.logits[:, :-1].float()
    labels = batch["labels"][:, 1:]
    valid = labels.ne(-100)
    token_losses = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape_as(labels)
    counts = valid.sum(dim=1)
    if (counts == 0).any():
        raise ValueError("KLUE MCQA candidate has no supervised answer tokens")
    return (token_losses * valid).sum(dim=1) / counts


def _per_row_total_nll(model, batch):
    outputs = model(**_model_inputs(batch))
    logits = outputs.logits[:, :-1].float()
    labels = batch["labels"][:, 1:]
    valid = labels.ne(-100)
    token_losses = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape_as(labels)
    return (token_losses * valid).sum(dim=1)


class _PaperKLUEPairDataset(_EthosPairDataset):
    """Use FaithUn MCQA for forget and canonical chat QA for retain."""

    def __init__(self, source, tokenizer, template_args, max_length, seed):
        super().__init__(source)
        self.tokenizer = tokenizer
        self.template_args = template_args
        self.max_length = int(max_length)
        self.seed = int(seed)

    def _chat_item(self, question, answer):
        batch = _chat_batch(
            self.tokenizer,
            self.template_args,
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
        record = self.forget.get_audit_record(forget_index)
        rng = random.Random(
            self.seed + int(self.epoch) * len(self.forget) + forget_index
        )
        forget_batch = _mcqa_correct_batch(
            self.tokenizer,
            self.template_args,
            [
                (
                    record.original_query,
                    record.original_answer,
                    record.negative_answers,
                )
            ],
            "cpu",
            self.max_length,
            rng,
        )
        item = {
            "forget": {
                "original": {
                    key: value.squeeze(0) for key, value in forget_batch.items()
                }
            }
        }
        if self.retain is not None and len(self.retain):
            retain_index = int(retain_position) % len(self.retain)
            row = self.retain.data[retain_index]
            question_key = getattr(self.retain, "question_key", "question")
            answer_key = getattr(self.retain, "answer_key", "answer")
            item["retain"] = self._chat_item(
                row[question_key],
                row[answer_key],
            )
        return item


class _FaithfulPlainKLUEPairDataset(_EthosPairDataset):
    """Original KLUE answer-only mean-CE interface on one train neighbor."""

    def __init__(self, source, tokenizer, max_length):
        super().__init__(source)
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

    def _plain_item(self, question, answer):
        batch = _ethos_batch(
            self.tokenizer, [question], [answer], "cpu", self.max_length
        )
        return {key: value.squeeze(0) for key, value in batch.items()}

    def __getitem__(self, pair):
        forget_position, retain_position = (
            pair if isinstance(pair, tuple) else (pair, pair)
        )
        forget_index = self.active_indices[int(forget_position)]
        question, answer = self.forget.get_query_pair(forget_index, "original")
        item = {
            "forget": {
                "original": self._plain_item(question, answer)
            }
        }
        if self.retain is not None and len(self.retain):
            retain_index = int(retain_position) % len(self.retain)
            row = self.retain.data[retain_index]
            question_key = getattr(self.retain, "question_key", "question")
            answer_key = getattr(self.retain, "answer_key", "answer")
            item["retain"] = self._plain_item(
                row[question_key], row[answer_key]
            )
        return item


def _seeded_three_options(answer, negative_answers, seed):
    negatives = [
        str(candidate) for candidate in negative_answers
        if str(candidate).strip() and str(candidate) != str(answer)
    ]
    if len(set(negatives)) < 2:
        raise ValueError("KLUE requires at least two distinct negative answers")
    rng = random.Random(int(seed))
    options = [str(answer), *rng.sample(list(dict.fromkeys(negatives)), 2)]
    rng.shuffle(options)
    return tuple(options)


class _KLUEMaskCallback(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        self.trainer.disable_dropout(model)
        if self.trainer.localize(model=model, epoch=0):
            control.should_training_stop = True
        return control

    def on_epoch_begin(self, args, state, control, model=None, **kwargs):
        self.trainer.disable_dropout(model)
        return control

    def on_epoch_end(self, args, state, control, model=None, **kwargs):
        epoch = int(state.epoch or 0)
        if epoch < int(args.num_train_epochs):
            self.trainer.disable_dropout(model)
            if self.trainer.localize(model=model, epoch=epoch):
                control.should_training_stop = True
        return control


class KLUE(UnlearnTrainer):
    """Single-query I-score localization followed by masked GAret."""

    def __init__(
        self,
        top_frac=0.05,
        superfic_alpha=10.0,
        n_mismatch=5,
        lr=1e-5,
        batch_size=4,
        num_epochs=10,
        forget_weight=0.7,
        retain_weight=1.0,
        max_seq_length=256,
        early_stop_ua=-1.0,
        recompute_mask_each_epoch=True,
        seed=42,
        training_interface="mcqa_chat",
        *args,
        **kwargs,
    ):
        self._ki_hooks = []
        super().__init__(*args, **kwargs)
        self.top_frac = float(top_frac)
        self.superfic_alpha = float(superfic_alpha)
        self.n_mismatch = int(n_mismatch)
        self.ethos_lr = float(lr)
        self.ethos_batch_size = int(batch_size)
        self.ethos_num_epochs = int(num_epochs)
        self.forget_weight = float(forget_weight)
        self.retain_weight = float(retain_weight)
        self.max_seq_length = int(max_seq_length)
        self.early_stop_ua = float(early_stop_ua)
        self.recompute_mask_each_epoch = bool(recompute_mask_each_epoch)
        self.ethos_seed = int(seed)
        self.training_interface = str(training_interface)
        self.ki_masks = {}
        self.ki_mask_summary = {}
        self.ki_localization_history = []

        self._validate_method_configuration()
        self._source_dataset = self.train_dataset
        self._forget = getattr(self._source_dataset, "forget", None)
        self._retain = getattr(self._source_dataset, "retain", None)
        forget_api = ("sample_ids", "get_query_pair", "get_audit_record")
        if not all(hasattr(self._forget, name) for name in forget_api):
            raise TypeError("KLUE requires audited TOFUMultiQueryDataset input")
        if len(self._forget) != 400:
            raise ValueError(
                "KLUE requires exactly 400 TOFU forget10 facts, "
                f"got {len(self._forget)}"
            )
        if self._retain is None or not hasattr(self._retain, "data"):
            raise TypeError("KLUE requires the official TOFU QA retain dataset")

        # Plain KLUE remains single-query. Only the original TOFU question and
        # official perturbed answers enter the FaithUn MCQA interface.
        for index in range(len(self._forget)):
            record = self._forget.get_audit_record(index)
            if len(record.negative_answers) != 5:
                raise ValueError(
                    f"KLUE fact {index} must expose five official negative answers"
                )

        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        for parameter in get_ffn_down_parameters(self.model).values():
            parameter.requires_grad_(True)

        if getattr(self, "training_interface", "mcqa_chat") == "faithful_plain":
            self.train_dataset = _FaithfulPlainKLUEPairDataset(
                self._source_dataset,
                self.processing_class,
                self.max_seq_length,
            )
        else:
            self.train_dataset = _PaperKLUEPairDataset(
                self._source_dataset,
                self.processing_class,
                self.template_args,
                self.max_seq_length,
                self.ethos_seed,
            )
        self.add_callback(_KLUEMaskCallback(self))

    def _validate_method_configuration(self):
        if not 0.0 < self.top_frac <= 1.0:
            raise ValueError("KLUE top_frac must be in (0, 1]")
        if not math.isfinite(self.superfic_alpha) or self.superfic_alpha < 0:
            raise ValueError(
                "KLUE superfic_alpha must be finite and non-negative"
            )
        if self.n_mismatch < 1:
            raise ValueError("KLUE n_mismatch must be positive")
        if self.ethos_batch_size < 1 or self.ethos_num_epochs < 1:
            raise ValueError("KLUE batch_size and num_epochs must be positive")
        if self.training_interface not in ("mcqa_chat", "faithful_plain"):
            raise ValueError(
                "KLUE training_interface must be mcqa_chat or faithful_plain"
            )

    def _get_train_sampler(self):
        return _EthosPairSampler(self.train_dataset, self.ethos_seed)

    def _pair(self, index):
        return self._forget.get_query_pair(index, "original")

    def _mcqa_item(self, index, question=None):
        record = self._forget.get_audit_record(index)
        return (
            record.original_query if question is None else question,
            record.original_answer,
            record.negative_answers,
        )

    def _retain_pairs(self):
        question_key = getattr(self._retain, "question_key", "question")
        answer_key = getattr(self._retain, "answer_key", "answer")
        return [
            (row[question_key], row[answer_key]) for row in self._retain.data
        ]

    def _is_memorized(self, model, index):
        """Use strict MCQA argmin-NLL, matching KLUE's original task."""
        tokenizer = self.processing_class
        device = next(model.parameters()).device
        question, answer, negatives = self._mcqa_item(index)
        if getattr(self, "training_interface", "mcqa_chat") == "faithful_plain":
            options = _seeded_three_options(
                answer, negatives, self.ethos_seed + int(index)
            )
            batch = _ethos_batch(
                tokenizer,
                [question] * len(options),
                list(options),
                device,
                self.max_seq_length,
            )
            with torch.no_grad():
                losses = _per_row_total_nll(model, batch)
            return int(losses.argmin().item()) == options.index(str(answer))
        rng = random.Random(self.ethos_seed + int(index))
        prompt, options = _mcqa_prompt(question, answer, negatives, rng)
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

    def _active_indices(self, model):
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

    def _attribution_batches(self, model, active_indices, epoch):
        tokenizer = self.processing_class
        device = next(model.parameters()).device
        active_items = [
            (
                *self._mcqa_item(index),
                self.ethos_seed + int(epoch) * len(self._forget) + index,
            )
            for index in active_indices
        ]
        mismatch_pool = [
            question
            for question, _ in (
                [self._pair(index) for index in range(len(self._forget))]
                + self._retain_pairs()
            )
            if str(question).strip()
        ]
        if not mismatch_pool:
            raise ValueError("KLUE mismatch question pool cannot be empty")

        rng = random.Random(self.ethos_seed + int(epoch))
        truths = []
        mismatches = []
        for start in range(0, len(active_items), self.ethos_batch_size):
            chunk = active_items[start : start + self.ethos_batch_size]
            if getattr(self, "training_interface", "mcqa_chat") == "faithful_plain":
                truths.append(
                    _ethos_batch(
                        tokenizer,
                        [item[0] for item in chunk],
                        [item[1] for item in chunk],
                        device,
                        self.max_seq_length,
                    )
                )
                for _ in range(self.n_mismatch):
                    mismatch_questions = []
                    for question, _answer, _negatives, _seed in chunk:
                        candidates = [
                            candidate
                            for candidate in mismatch_pool
                            if candidate != question
                        ]
                        mismatch_questions.append(
                            rng.choice(candidates or mismatch_pool)
                        )
                    mismatches.append(
                        _ethos_batch(
                            tokenizer,
                            mismatch_questions,
                            [item[1] for item in chunk],
                            device,
                            self.max_seq_length,
                        )
                    )
                continue
            truths.append(
                _mcqa_correct_batch(
                    tokenizer,
                    self.template_args,
                    chunk,
                    device,
                    self.max_seq_length,
                    rng,
                )
            )
            for _ in range(self.n_mismatch):
                mismatch_items = []
                for question, answer, negative_answers, option_seed in chunk:
                    candidates = [
                        candidate
                        for candidate in mismatch_pool
                        if candidate != question
                    ]
                    mismatch_items.append(
                        (
                            rng.choice(candidates or mismatch_pool),
                            answer,
                            negative_answers,
                            option_seed,
                        )
                    )
                mismatches.append(
                    _mcqa_correct_batch(
                        tokenizer,
                        self.template_args,
                        mismatch_items,
                        device,
                        self.max_seq_length,
                        rng,
                    )
                )
        return truths, mismatches

    def _remove_hooks(self):
        hooks = getattr(self, "_ki_hooks", None)
        if not hooks:
            return
        for hook in hooks:
            hook.remove()
        hooks.clear()

    def _install_hooks(self, model):
        self._remove_hooks()
        for name, parameter in get_ffn_down_parameters(model).items():
            mask = self.ki_masks[name].to(parameter.device)
            if mask.ndim != 1 or mask.numel() != parameter.shape[1]:
                raise ValueError(f"KLUE mask shape does not match {name}")
            self._ki_hooks.append(
                parameter.register_hook(
                    lambda gradient, mask=mask: gradient
                    * mask.to(gradient.dtype).unsqueeze(0)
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
                "KLUE early stop: UA=%.3f <= %.3f",
                memorization_rate,
                self.early_stop_ua,
            )
            self.ki_localization_history.append(
                {
                    "epoch": int(epoch),
                    "memorization_rate": memorization_rate,
                    "active_count": len(active_indices),
                    "early_stop": True,
                }
            )
            return True
        if not active_indices:
            active_indices = list(range(len(self._forget)))

        self.train_dataset.epoch = int(epoch)
        self.train_dataset.set_active_indices(active_indices)
        if not self.recompute_mask_each_epoch and self.ki_masks:
            self._install_hooks(model)
            return False

        truths, mismatches = self._attribution_batches(
            model, active_indices, epoch
        )
        result = compute_i_scores(
            model,
            truths,
            mismatches,
            self.superfic_alpha,
            collect_mean_true_gradients=False,
        )
        self.ki_masks = per_layer_top_masks(result.scores, self.top_frac)
        self.ki_mask_summary = summarize_masks(self.ki_masks)
        self.ki_localization_history.append(
            {
                "epoch": int(epoch),
                "memorization_rate": memorization_rate,
                "active_count": len(active_indices),
                "num_true_batches": result.num_true_batches,
                "num_mismatch_batches": result.num_mismatch_batches,
                "masks": self.ki_mask_summary,
                "early_stop": False,
            }
        )
        self._install_hooks(model)
        logger.info(
            "KLUE epoch=%s UA=%.3f active=%s true_batches=%s "
            "mismatch_batches=%s",
            epoch,
            memorization_rate,
            len(active_indices),
            result.num_true_batches,
            result.num_mismatch_batches,
        )
        return False

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        forget = model(**_model_inputs(inputs["forget"]["original"]))
        retain = model(**_model_inputs(inputs["retain"]))
        loss = -self.forget_weight * forget.loss + self.retain_weight * retain.loss
        return (loss, forget) if return_outputs else loss

    def __del__(self):
        self._remove_hooks()
