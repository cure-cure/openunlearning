"""Ethos-faithful CAR adapted only at the TOFU data boundary."""

import random

import torch
from torch.utils.data import Dataset, Sampler
from transformers import TrainerCallback

from trainer.unlearn.base import UnlearnTrainer
from trainer.unlearn.ki_ethos import (
    build_ethos_answer_batch,
    is_ethos_memorized,
    tokenize_ethos_pair,
)
from trainer.unlearn.ki_audit import atomic_write_json
from trainer.unlearn.ki_selection import (
    answer_average_nlls,
    select_competitive_fake_answers,
)


def _inputs(batch):
    return {key: batch[key] for key in ("input_ids", "attention_mask", "labels")}


def _model_device(model):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


class EthosCARTrainDataset(Dataset):
    """Flatten both official query views and cycle retain by shuffled position."""

    VIEW_NAMES = ("original", "paraphrase")

    def __init__(
        self, forget, retain, selected_option_indices, tokenizer, max_length=256
    ):
        self.forget = forget
        self.retain = retain
        self.tokenizer, self.max_length = tokenizer, int(max_length)
        self.selected_option_indices = tuple(int(i) for i in selected_option_indices)
        if len(self.selected_option_indices) != len(forget):
            raise ValueError("CAR selection count must equal the full forget dataset")
        if len(retain) < 1:
            raise ValueError("CAR requires a non-empty retain dataset")
        expected = int(getattr(forget, "expected_num_negative_answers", 5))
        if any(index < 0 or index >= expected for index in self.selected_option_indices):
            raise ValueError("CAR selected option index is out of range")

    def __len__(self):
        return len(self.forget) * len(self.VIEW_NAMES)

    def __getitem__(self, index):
        if isinstance(index, tuple):
            flat_index, shuffled_position = index
        else:
            flat_index = shuffled_position = index
        sample_index, view_index = divmod(int(flat_index), len(self.VIEW_NAMES))
        view_name = self.VIEW_NAMES[view_index]
        option_index = self.selected_option_indices[sample_index]
        record = self.forget.get_audit_record(sample_index)
        if view_name == "original":
            question, true_answer = record.original_query, record.original_answer
        else:
            question = record.paraphrased_query
            true_answer = record.paraphrased_answer
        fake_answer = record.negative_answers[option_index]
        retain_row = self.retain.data[int(shuffled_position) % len(self.retain)]
        return {
            "forget": tokenize_ethos_pair(
                self.tokenizer, question, fake_answer, self.max_length
            ),
            "true": tokenize_ethos_pair(
                self.tokenizer, question, true_answer, self.max_length
            ),
            "retain": tokenize_ethos_pair(
                self.tokenizer,
                retain_row[self.retain.question_key],
                retain_row[self.retain.answer_key],
                self.max_length,
            ),
        }


class EthosEpochShuffleSampler(Sampler):
    """Match Ethos persistent Python random shuffle once per epoch."""

    def __init__(self, data_source, seed):
        self.data_source = data_source
        self._rng = random.Random(int(seed))

    def __len__(self):
        return len(self.data_source)

    def __iter__(self):
        indices = list(range(len(self.data_source)))
        self._rng.shuffle(indices)
        return iter(
            (flat_index, position)
            for position, flat_index in enumerate(indices)
        )


class EthosCARMemorizationCallback(TrainerCallback):
    """Run the original CAR greedy memorization check before every epoch."""

    def __init__(self, trainer):
        self.trainer = trainer

    def on_epoch_begin(self, args, state, control, model=None, **kwargs):
        result = self.trainer._memorization_check(model or self.trainer.model, state)
        if (
            self.trainer.early_stop_ua > 0
            and result["ethos_memorized_ua"] <= self.trainer.early_stop_ua
        ):
            control.should_training_stop = True
        return control


class CAR(UnlearnTrainer):
    """Positive fake-answer rewriting with the original Ethos training flow."""

    def __init__(
        self,
        lr=1e-5,
        num_epochs=10,
        forget_weight=1.0,
        retain_weight=1.0,
        seed=42,
        max_seq_length=256,
        batch_size=4,
        early_stop_ua=-1.0,
        true_suppress_weight=0.0,
        expected_num_candidates=5,
        monitor_memorization=True,
        *args,
        **kwargs,
    ):
        self.ethos_lr = float(lr)
        self.ethos_num_epochs = int(num_epochs)
        self.forget_weight = float(forget_weight)
        self.retain_weight = float(retain_weight)
        self.ethos_seed = int(seed)
        self.max_seq_length = int(max_seq_length)
        self.ethos_batch_size = int(batch_size)
        self.early_stop_ua = float(early_stop_ua)
        self.true_suppress_weight = float(true_suppress_weight)
        self.expected_num_candidates = int(expected_num_candidates)
        self.monitor_memorization = bool(monitor_memorization)
        self._loss_totals = {"fake": 0.0, "true": 0.0, "retain": 0.0}
        self._loss_count = 0

        model = kwargs.get("model")
        train_dataset = kwargs.get("train_dataset")
        data_collator = kwargs.get("data_collator")
        training_args = kwargs.get("args")
        if model is None or train_dataset is None or data_collator is None:
            raise ValueError("CAR requires model, train_dataset, and data_collator")
        forget = getattr(train_dataset, "forget", None)
        retain = getattr(train_dataset, "retain", None)
        if forget is None or retain is None:
            raise TypeError("CAR requires forget and retain datasets")
        self._car_forget = forget
        if not hasattr(forget, "get_shared_fake_views"):
            raise TypeError("CAR requires TOFUMultiQueryDataset forget data")
        if len(forget) != 400:
            raise ValueError(
                f"TOFU full-data CAR requires all 400 forget examples, got {len(forget)}"
            )

        selection_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.to(selection_device)
        selection, correct_losses = self._select_fixed_fake_answers(model, forget)
        kwargs["train_dataset"] = EthosCARTrainDataset(
            forget,
            retain,
            selection.selected_indices.tolist(),
            kwargs.get("processing_class"),
            self.max_seq_length,
        )
        self._write_selection_audit(
            training_args.output_dir, forget, selection, correct_losses
        )

        try:
            from peft import LoraConfig, get_peft_model
        except ImportError as error:
            raise ImportError(
                "CAR requires a Transformers-compatible peft installation"
            ) from error
        lora_config = LoraConfig(
            r=8,
            lora_alpha=16,
            target_modules=[
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj",
            ],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
        )
        kwargs["model"] = get_peft_model(model, lora_config)
        super().__init__(*args, **kwargs)
        if self.monitor_memorization:
            self.add_callback(EthosCARMemorizationCallback(self))

    def _memorization_check(self, model, state):
        active_indices = []
        for index in range(len(self._car_forget)):
            record = self._car_forget.get_audit_record(index)
            if is_ethos_memorized(
                model,
                self.processing_class,
                record.original_query,
                record.original_answer,
                self.max_seq_length,
            ):
                active_indices.append(index)
        epoch = int(state.epoch or 0) + 1
        result = {
            "schema_version": 1,
            "epoch": epoch,
            "num_forget_facts": len(self._car_forget),
            "active_count": len(active_indices),
            "ethos_memorized_ua": len(active_indices) / len(self._car_forget),
            "active_indices": active_indices,
            "metric_note": "Ethos greedy open-QA diagnostic; not ki_tofu_ua",
        }
        atomic_write_json(
            f"{self.args.output_dir}/CAR_MEMORIZATION_EPOCH_{epoch}.json",
            result,
        )
        self.log(
            {
                "car_ethos_memorized_ua": result["ethos_memorized_ua"],
                "car_ethos_active_count": result["active_count"],
            }
        )
        return result

    def _select_fixed_fake_answers(self, model, forget):
        """Select once on original queries before LoRA, as in Ethos CAR."""
        device = _model_device(model)
        option_names = tuple(
            f"option_{index}" for index in range(self.expected_num_candidates)
        )
        candidate_columns = {name: [] for name in option_names}
        correct_columns = []
        was_training = model.training
        model.eval()
        try:
            for start in range(0, len(forget), self.ethos_batch_size):
                stop = min(start + self.ethos_batch_size, len(forget))
                records = [
                    forget.get_audit_record(index) for index in range(start, stop)
                ]
                questions = [record.original_query for record in records]
                for option_name in option_names:
                    option_index = int(option_name.rsplit("_", 1)[1])
                    candidate_batch = build_ethos_answer_batch(
                        forget.tokenizer,
                        questions,
                        [record.negative_answers[option_index] for record in records],
                        device,
                        self.max_seq_length,
                    )
                    candidate_columns[option_name].append(
                        answer_average_nlls(model, candidate_batch)
                    )
                correct_batch = build_ethos_answer_batch(
                    forget.tokenizer,
                    questions,
                    [record.original_answer for record in records],
                    device,
                    self.max_seq_length,
                )
                correct_columns.append(
                    answer_average_nlls(model, correct_batch)
                )
        finally:
            model.train(was_training)
        losses = {
            option_name: torch.cat(parts)
            for option_name, parts in candidate_columns.items()
        }
        return (
            select_competitive_fake_answers(
                losses, expected_num_candidates=self.expected_num_candidates
            ),
            torch.cat(correct_columns),
        )

    def _write_selection_audit(self, output_dir, forget, selection, correct_losses):
        records = []
        for row_index in range(len(forget)):
            source = forget.get_audit_record(row_index)
            selected_index = int(selection.selected_indices[row_index])
            correct_loss = float(correct_losses[row_index])
            best_fake_loss = float(selection.best_avg_losses[row_index])
            records.append(
                {
                    "sample_id": source.sample_id,
                    "row_index": row_index,
                    "original_query": source.original_query,
                    "original_answer": source.original_answer,
                    "paraphrased_query": source.paraphrased_query,
                    "paraphrased_answer": source.paraphrased_answer,
                    "negative_answers": list(source.negative_answers),
                    "candidate_original_query_avg_nlls": [
                        float(value)
                        for value in selection.candidate_avg_losses[row_index]
                    ],
                    "selected_index": selected_index,
                    "selected_fake_answer": source.negative_answers[selected_index],
                    "correct_original_answer_avg_nll": correct_loss,
                    "best_fake_avg_nll": best_fake_loss,
                    "fake_minus_correct_nll_margin": best_fake_loss - correct_loss,
                }
            )
        atomic_write_json(
            f"{output_dir}/CAR_FAKE_SELECTION_AUDIT.json",
            {
                "schema_version": 1,
                "selection_timing": "once_before_lora_training",
                "selection_query_view": "original",
                "num_forget_facts": len(forget),
                "num_query_views_per_fact": 2,
                "num_flat_forget_pairs": len(forget) * 2,
                "expected_num_candidates": self.expected_num_candidates,
                "seed": self.ethos_seed,
                "max_seq_length": self.max_seq_length,
                "records": records,
            },
        )

    def _get_train_sampler(self, train_dataset=None):
        dataset = train_dataset if train_dataset is not None else self.train_dataset
        return EthosEpochShuffleSampler(dataset, self.ethos_seed)

    def compute_loss(
        self, model, inputs, return_outputs=False, num_items_in_batch=None
    ):
        fake_output = model(**_inputs(inputs["forget"]))
        true_output = model(**_inputs(inputs["true"]))
        retain_output = model(**_inputs(inputs["retain"]))
        loss = (
            self.forget_weight * fake_output.loss
            - self.true_suppress_weight * true_output.loss
            + self.retain_weight * retain_output.loss
        )
        self._loss_totals["fake"] += float(fake_output.loss.detach())
        self._loss_totals["true"] += float(true_output.loss.detach())
        self._loss_totals["retain"] += float(retain_output.loss.detach())
        self._loss_count += 1
        return (loss, retain_output) if return_outputs else loss

    def log(self, logs, start_time=None):
        if "loss" in logs and self._loss_count:
            count = float(self._loss_count)
            logs = dict(logs)
            logs.update(
                {
                    "car_fake_loss": self._loss_totals["fake"] / count,
                    "car_true_loss": self._loss_totals["true"] / count,
                    "car_retain_loss": self._loss_totals["retain"] / count,
                }
            )
            self._loss_totals = {"fake": 0.0, "true": 0.0, "retain": 0.0}
            self._loss_count = 0
        return super().log(logs, start_time=start_time)

    def save_model(self, output_dir=None, _internal_call=False):
        output_dir = output_dir or self.args.output_dir
        model = self.model
        if hasattr(model, "merge_and_unload"):
            merged = model.merge_and_unload()
            merged.save_pretrained(output_dir, safe_serialization=True)
            if self.processing_class is not None:
                self.processing_class.save_pretrained(output_dir)
            self.model = model
        else:
            super().save_model(output_dir, _internal_call=_internal_call)
