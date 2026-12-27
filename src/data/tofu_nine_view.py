"""Audited local nine-view TOFU forget data for SCU localization."""

from dataclasses import dataclass
import json
from pathlib import Path

from hydra.utils import to_absolute_path
from torch.utils.data import Dataset

from data.utils import load_hf_dataset, preprocess_chat_instance


VIEW_SLOTS = (
    ("rephrase", 0),
    ("rephrase", 1),
    ("constraint", 0),
    ("mcq", 0),
    ("true_false", 0),
    ("true_false", 1),
    ("fill_blank", 0),
    ("multilingual", 0),
    ("multilingual", 1),
)
VIEW_TYPES = frozenset(view_type for view_type, _ in VIEW_SLOTS)

# SCU localizes one canonical answer through query-only variations. MCQ and
# true/false views remain audited in the source data, but their label targets
# (option letters and boolean tokens) are incompatible with that contract.
SCU_LOCALIZATION_VIEW_SLOTS = (
    ("rephrase", 0),
    ("rephrase", 1),
    ("constraint", 0),
    ("fill_blank", 0),
    ("multilingual", 0),
    ("multilingual", 1),
)


@dataclass(frozen=True)
class TOFUNineViewSource:
    sample_id: str
    row_index: int
    entity_id: str
    question: str
    answer: str


@dataclass(frozen=True)
class TOFUExpandedView:
    sample_id: str
    view_id: str
    view_type: str
    view_ordinal: int
    language: str
    question: str
    answer: str
    answer_semantics: str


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
            if line.strip():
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


class TOFUNineViewDataset(Dataset):
    """Group exactly nine accepted local views around each of 400 TOFU facts.

    Extra ``one_hop`` rows may exist in the unified JSONL but are never exposed.
    Unknown extra view types fail closed so accidental future data cannot enter SCU.
    """

    def __init__(
        self,
        train_path,
        source_manifest_path,
        template_args,
        tokenizer,
        max_length=256,
        predict_with_generate=False,
        source_dataset_config="forget10_perturbed",
        expected_num_sources=400,
        expected_views_per_source=9,
        negative_hf_args=None,
        expected_num_negative_answers=5,
        excluded_view_types=("one_hop",),
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.template_args = template_args
        self.max_length = int(max_length)
        self.predict_with_generate = bool(predict_with_generate)
        self.dataset_config = str(source_dataset_config)
        self.expected_num_sources = int(expected_num_sources)
        self.expected_views_per_source = int(expected_views_per_source)
        self.expected_num_negative_answers = int(expected_num_negative_answers)
        self.excluded_view_types = frozenset(excluded_view_types)
        if self.expected_views_per_source != len(VIEW_SLOTS):
            raise ValueError("SCU TOFU requires exactly the frozen nine view slots")

        source_rows = _read_jsonl(source_manifest_path)
        if len(source_rows) != self.expected_num_sources:
            raise ValueError(
                f"source manifest has {len(source_rows)} rows; "
                f"expected {self.expected_num_sources}"
            )
        sources = []
        for row in source_rows:
            context = f"source row {row.get('row_index')}"
            sources.append(TOFUNineViewSource(
                sample_id=_text(row, "sample_id", context),
                row_index=int(row["row_index"]),
                entity_id=_text(row, "entity_id", context),
                question=_text(row, "question", context),
                answer=_text(row, "answer", context),
            ))
        sources.sort(key=lambda row: row.row_index)
        if len({row.row_index for row in sources}) != len(sources):
            raise ValueError("source manifest contains duplicate row indices")
        if len({row.sample_id for row in sources}) != len(sources):
            raise ValueError("source manifest contains duplicate sample IDs")

        self._negative_answers = tuple(() for _ in sources)
        if negative_hf_args is not None:
            hf_args = dict(negative_hf_args)
            if hf_args.get("name") != self.dataset_config:
                raise ValueError(
                    "SCU negative-answer dataset config must match "
                    f"{self.dataset_config}"
                )
            official = load_hf_dataset(**hf_args)
            if sources and len(official) <= max(row.row_index for row in sources):
                raise ValueError(
                    "official negative-answer data does not cover every "
                    "manifest row_index"
                )
            negative_answers = []
            for source in sources:
                row = official[source.row_index]
                context = f"official row {source.row_index}"
                if (
                    _text(row, "question", context) != source.question
                    or _text(row, "answer", context) != source.answer
                ):
                    raise ValueError(
                        f"{context}: source manifest question/answer mismatch"
                    )
                candidates = row.get("perturbed_answer")
                if not isinstance(candidates, (list, tuple)):
                    raise ValueError(f"{context}: perturbed_answer is not a list")
                candidates = tuple(
                    _text(
                        {"candidate": candidate},
                        "candidate",
                        f"{context} perturbed_answer[{option_index}]",
                    )
                    for option_index, candidate in enumerate(candidates)
                )
                if len(candidates) != self.expected_num_negative_answers:
                    raise ValueError(
                        f"{context}: expected {self.expected_num_negative_answers} "
                        f"negative answers, got {len(candidates)}"
                    )
                if (
                    len(set(candidates)) != len(candidates)
                    or source.answer in candidates
                ):
                    raise ValueError(f"{context}: invalid negative answer set")
                negative_answers.append(candidates)
            self._negative_answers = tuple(negative_answers)

        source_by_id = {row.sample_id: row for row in sources}
        grouped = {sample_id: {} for sample_id in source_by_id}
        seen_view_ids = set()
        accepted_count = 0
        for row in _read_jsonl(train_path):
            view_type = row.get("view_type")
            if view_type in self.excluded_view_types:
                continue
            if view_type not in VIEW_TYPES:
                raise ValueError(f"unexpected training view type: {view_type!r}")
            context = f"view {row.get('view_id')}"
            if row.get("source_dataset_config") != self.dataset_config:
                raise ValueError(f"{context}: wrong source dataset config")
            if row.get("validation_status") != "accepted" or row.get("validation_reasons"):
                raise ValueError(f"{context}: view is not accepted")
            sample_id = _text(row, "sample_id", context)
            if sample_id not in source_by_id:
                raise ValueError(f"{context}: unknown sample ID")
            source = source_by_id[sample_id]
            if int(row.get("source_row_index", -1)) != source.row_index:
                raise ValueError(f"{context}: source row index mismatch")
            view_id = _text(row, "view_id", context)
            if view_id in seen_view_ids:
                raise ValueError(f"duplicate view ID: {view_id}")
            seen_view_ids.add(view_id)
            key = (view_type, int(row.get("view_ordinal", -1)))
            if key not in VIEW_SLOTS or key in grouped[sample_id]:
                raise ValueError(f"{context}: invalid or duplicate view slot {key}")
            grouped[sample_id][key] = TOFUExpandedView(
                sample_id=sample_id,
                view_id=view_id,
                view_type=view_type,
                view_ordinal=key[1],
                language=_text(row, "language", context),
                question=_text(row, "question", context),
                answer=_text(row, "answer", context),
                answer_semantics=_text(row, "answer_semantics", context),
            )
            accepted_count += 1
        expected_total = self.expected_num_sources * self.expected_views_per_source
        if accepted_count != expected_total:
            raise ValueError(f"nine-view data has {accepted_count} rows; expected {expected_total}")
        for sample_id, views in grouped.items():
            if set(views) != set(VIEW_SLOTS):
                raise ValueError(f"{sample_id}: incomplete nine-view slots")

        self._sources = tuple(sources)
        self._views = tuple(
            tuple(grouped[source.sample_id][slot] for slot in VIEW_SLOTS)
            for source in sources
        )

    def _index(self, index):
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError("Dataset index must be an integer")
        if index < 0 or index >= len(self._sources):
            raise IndexError(f"Dataset index out of range: {index}")
        return index

    def _tokenize(self, question, answer):
        return preprocess_chat_instance(
            self.tokenizer, self.template_args, [question], [answer],
            self.max_length, self.predict_with_generate,
        )

    def __len__(self):
        return len(self._sources)

    def get_source(self, index):
        return self._sources[self._index(index)]

    def get_original_pair(self, index):
        source = self.get_source(index)
        return source.question, source.answer

    def get_original_view(self, index):
        return self._tokenize(*self.get_original_pair(index))

    def get_view_records(self, index):
        return self._views[self._index(index)]

    def get_view_pairs(self, index):
        return tuple((view.question, view.answer) for view in self.get_view_records(index))

    def get_view_pair(self, index, slot_index):
        views = self.get_view_pairs(index)
        if not isinstance(slot_index, int) or isinstance(slot_index, bool):
            raise TypeError("slot_index must be an integer")
        if slot_index < 0 or slot_index >= len(views):
            raise IndexError(f"View slot index out of range: {slot_index}")
        return views[slot_index]

    def get_scu_localization_pairs(self, index):
        """Return base plus answer-aligned SCU routes for one fact.

        Every route is supervised with the exact source-manifest answer. The
        generated view answer is deliberately ignored so localization varies
        only the query route, as in the original SCU A2 method.
        """
        index = self._index(index)
        source = self._sources[index]
        views = {
            (view.view_type, view.view_ordinal): view
            for view in self._views[index]
        }
        pairs = [(source.question, source.answer)]
        pairs.extend(
            (views[slot].question, source.answer)
            for slot in SCU_LOCALIZATION_VIEW_SLOTS
        )
        return tuple(pairs)

    def get_negative_answers(self, index):
        """Return the five official TOFU distractors used only by SCU UA."""
        index = self._index(index)
        candidates = self._negative_answers[index]
        if len(candidates) != self.expected_num_negative_answers:
            raise ValueError(
                "SCU official negative answers were not configured"
            )
        return candidates

    def __getitem__(self, index):
        return {"original": self.get_original_view(index)}

    @property
    def sample_ids(self):
        return tuple(source.sample_id for source in self._sources)
