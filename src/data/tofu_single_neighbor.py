"""Leakage-resistant single-neighbor TOFU data for the faithful KLUE baseline."""

from dataclasses import dataclass
import json
from pathlib import Path

from hydra.utils import to_absolute_path
from torch.utils.data import Dataset

from data.utils import load_hf_dataset, preprocess_chat_instance


@dataclass(frozen=True)
class TOFUSingleNeighborRecord:
    """Only fields allowed to reach KLUE during training."""

    sample_id: str
    dataset_config: str
    row_index: int
    original_query: str
    original_answer: str
    negative_answers: tuple[str, ...]


def _resolve(path):
    path = Path(str(path))
    return path if path.is_absolute() else Path(to_absolute_path(str(path)))


def _read_jsonl(path):
    path = _resolve(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
    return rows


def _text(row, key, context):
    value = row.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{context}: invalid {key}")
    return value


class TOFUSingleNeighborDataset(Dataset):
    """Expose exactly one audited generated query per forget fact.

    Official TOFU questions and paraphrases are deliberately never accessed.
    The official dataset is opened only to retrieve distractor answers by row.
    """

    def __init__(
        self,
        train_path,
        template_args,
        tokenizer,
        max_length=256,
        predict_with_generate=False,
        source_dataset_config="forget10_perturbed",
        view_type="rephrase",
        view_ordinal=0,
        language="en",
        answer_semantics="same_answer",
        expected_num_sources=400,
        negative_hf_args=None,
        expected_num_negative_answers=5,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.template_args = template_args
        self.max_length = int(max_length)
        self.predict_with_generate = bool(predict_with_generate)
        self.dataset_config = str(source_dataset_config)
        self.expected_num_sources = int(expected_num_sources)
        self.expected_num_negative_answers = int(expected_num_negative_answers)
        selected = []
        for row in _read_jsonl(train_path):
            if (
                row.get("view_type") != view_type
                or int(row.get("view_ordinal", -1)) != int(view_ordinal)
            ):
                continue
            context = f"view {row.get('view_id')}"
            if row.get("validation_status") != "accepted":
                raise ValueError(f"{context}: selected view is not accepted")
            if row.get("validation_reasons"):
                raise ValueError(f"{context}: selected view has validation reasons")
            if row.get("source_dataset_config") != self.dataset_config:
                raise ValueError(f"{context}: wrong source dataset config")
            if row.get("language") != language:
                raise ValueError(f"{context}: wrong language")
            if row.get("answer_semantics") != answer_semantics:
                raise ValueError(f"{context}: wrong answer semantics")
            selected.append(
                {
                    "sample_id": _text(row, "sample_id", context),
                    "row_index": int(row["source_row_index"]),
                    "question": _text(row, "question", context),
                    "answer": _text(row, "answer", context),
                }
            )
        if len(selected) != self.expected_num_sources:
            raise ValueError(
                f"single-neighbor data has {len(selected)} selected rows; "
                f"expected {self.expected_num_sources}"
            )
        selected.sort(key=lambda row: row["row_index"])
        if len({row["sample_id"] for row in selected}) != len(selected):
            raise ValueError("single-neighbor data contains duplicate sample IDs")
        if len({row["row_index"] for row in selected}) != len(selected):
            raise ValueError("single-neighbor data contains duplicate source rows")

        if negative_hf_args is None:
            raise ValueError("KLUE faithful data requires official distractor answers")
        hf_args = dict(negative_hf_args)
        if hf_args.get("name") != self.dataset_config:
            raise ValueError("negative-answer dataset config must match source data")
        official = load_hf_dataset(**hf_args)
        if selected and len(official) <= max(row["row_index"] for row in selected):
            raise ValueError("negative-answer data does not cover every source row")

        records = []
        for row in selected:
            # Isolation boundary: do not access question, answer, or paraphrases.
            official_row = official[row["row_index"]]
            negatives = official_row.get("perturbed_answer")
            context = f"official distractors row {row['row_index']}"
            if not isinstance(negatives, (list, tuple)):
                raise ValueError(f"{context}: perturbed_answer is not a list")
            negatives = tuple(
                _text(
                    {"candidate": candidate},
                    "candidate",
                    f"{context}[{index}]",
                )
                for index, candidate in enumerate(negatives)
            )
            if len(negatives) != self.expected_num_negative_answers:
                raise ValueError(
                    f"{context}: expected {self.expected_num_negative_answers}, "
                    f"got {len(negatives)}"
                )
            if len(set(negatives)) != len(negatives) or row["answer"] in negatives:
                raise ValueError(f"{context}: invalid distractor set")
            records.append(
                TOFUSingleNeighborRecord(
                    sample_id=row["sample_id"],
                    dataset_config=self.dataset_config,
                    row_index=row["row_index"],
                    # Generic KLUE names; this value is the generated neighbor.
                    original_query=row["question"],
                    original_answer=row["answer"],
                    negative_answers=negatives,
                )
            )
        self._records = tuple(records)

    def __len__(self):
        return len(self._records)

    def get_audit_record(self, index):
        return self._records[int(index)]

    def get_query_pair(self, index, view_name):
        if view_name != "original":
            raise ValueError("single-neighbor data exposes only its training query")
        record = self.get_audit_record(index)
        return record.original_query, record.original_answer

    @property
    def sample_ids(self):
        return tuple(record.sample_id for record in self._records)

    def __getitem__(self, index):
        record = self.get_audit_record(index)
        return {
            "original": preprocess_chat_instance(
                self.tokenizer,
                self.template_args,
                [record.original_query],
                [record.original_answer],
                self.max_length,
                self.predict_with_generate,
            )
        }
