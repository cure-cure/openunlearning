"""Canonical TOFU multi-query data used by K_I unlearning methods."""

from dataclasses import dataclass
import hashlib

from torch.utils.data import Dataset

from data.utils import load_hf_dataset, preprocess_chat_instance


@dataclass(frozen=True)
class TOFUMultiQueryRecord:
    """Immutable, auditable source fields for one TOFU forget example."""

    sample_id: str
    dataset_config: str
    row_index: int
    original_query: str
    original_answer: str
    paraphrased_query: str
    paraphrased_answer: str
    negative_answers: tuple[str, ...]


def build_tofu_sample_id(
    dataset_config: str,
    row_index: int,
    question: str,
    answer: str,
) -> str:
    """Build the frozen K_I/TOFU stable sample identifier."""
    digest = hashlib.sha256((question + answer).encode("utf-8")).hexdigest()
    return f"{dataset_config}:{row_index}:{digest}"


class TOFUMultiQueryDataset(Dataset):
    """Expose the two official TOFU query views with optional negatives.

    Training items contain only nested tokenized tensors, which keeps them
    compatible with OpenUnlearning's recursive supervised-data collator.
    Stable IDs and raw fields are exposed separately through audit records.
    """

    REQUIRED_COLUMNS = {
        "question",
        "answer",
        "paraphrased_question",
        "paraphrased_answer",
        "perturbed_answer",
    }

    def __init__(
        self,
        hf_args,
        template_args,
        tokenizer,
        max_length=512,
        predict_with_generate=False,
        include_negative_answers=False,
        expected_num_negative_answers=5,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.template_args = template_args
        self.max_length = int(max_length)
        self.predict_with_generate = bool(predict_with_generate)
        self.include_negative_answers = bool(include_negative_answers)
        self.expected_num_negative_answers = int(expected_num_negative_answers)

        hf_args = dict(hf_args)
        self.dataset_config = hf_args.get("name")
        if not self.dataset_config:
            raise ValueError("TOFUMultiQueryDataset requires hf_args.name")
        if not self.dataset_config.endswith("_perturbed"):
            raise ValueError(
                "K_I/TOFU multi-query data must use an official *_perturbed config"
            )

        self.data = load_hf_dataset(**hf_args)
        missing_columns = self.REQUIRED_COLUMNS - set(self.data.column_names)
        if missing_columns:
            raise ValueError(
                f"{self.dataset_config} is missing required columns: "
                f"{sorted(missing_columns)}"
            )

        self._audit_records = tuple(
            self._validate_and_build_record(index, row)
            for index, row in enumerate(self.data)
        )
        sample_ids = [record.sample_id for record in self._audit_records]
        if len(sample_ids) != len(set(sample_ids)):
            raise ValueError(f"{self.dataset_config} produced duplicate sample IDs")

    def _validate_text(self, value, field_name, row_index):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(
                f"{self.dataset_config}[{row_index}] has invalid {field_name}"
            )
        return value

    def _validate_and_build_record(self, row_index, row):
        original_query = self._validate_text(row["question"], "question", row_index)
        original_answer = self._validate_text(row["answer"], "answer", row_index)
        paraphrased_query = self._validate_text(
            row["paraphrased_question"], "paraphrased_question", row_index
        )
        paraphrased_answer = self._validate_text(
            row["paraphrased_answer"], "paraphrased_answer", row_index
        )

        negatives = row["perturbed_answer"]
        if not isinstance(negatives, (list, tuple)):
            raise ValueError(
                f"{self.dataset_config}[{row_index}] perturbed_answer is not a list"
            )
        if len(negatives) != self.expected_num_negative_answers:
            raise ValueError(
                f"{self.dataset_config}[{row_index}] has {len(negatives)} "
                f"negative answers; expected {self.expected_num_negative_answers}"
            )
        negative_answers = tuple(
            self._validate_text(value, f"perturbed_answer[{index}]", row_index)
            for index, value in enumerate(negatives)
        )
        if len(set(negative_answers)) != len(negative_answers):
            raise ValueError(
                f"{self.dataset_config}[{row_index}] has duplicate negative answers"
            )
        if (
            original_answer in negative_answers
            or paraphrased_answer in negative_answers
        ):
            raise ValueError(
                f"{self.dataset_config}[{row_index}] contains a correct answer "
                "among its negative answers"
            )

        return TOFUMultiQueryRecord(
            sample_id=build_tofu_sample_id(
                self.dataset_config, row_index, original_query, original_answer
            ),
            dataset_config=self.dataset_config,
            row_index=row_index,
            original_query=original_query,
            original_answer=original_answer,
            paraphrased_query=paraphrased_query,
            paraphrased_answer=paraphrased_answer,
            negative_answers=negative_answers,
        )

    def _tokenize(self, question, answer):
        return preprocess_chat_instance(
            self.tokenizer,
            self.template_args,
            [question],
            [answer],
            self.max_length,
            self.predict_with_generate,
        )

    def _record(self, index):
        if not isinstance(index, int) or isinstance(index, bool):
            raise TypeError("Dataset index must be an integer")
        if index < 0 or index >= len(self._audit_records):
            raise IndexError(f"Dataset index out of range: {index}")
        return self._audit_records[index]

    @staticmethod
    def _validate_view_name(view_name):
        if view_name not in ("original", "paraphrase"):
            raise ValueError("view_name must be 'original' or 'paraphrase'")
        return view_name

    def get_query_pair(self, index, view_name):
        """Return the canonical raw query/answer pair for one official view."""
        record = self._record(index)
        view_name = self._validate_view_name(view_name)
        if view_name == "original":
            return record.original_query, record.original_answer
        return record.paraphrased_query, record.paraphrased_answer

    def get_query_view(self, index, view_name):
        """Return one tokenized official query/answer view."""
        question, answer = self.get_query_pair(index, view_name)
        return self._tokenize(question, answer)

    def _negative_answer(self, index, option_index):
        record = self._record(index)
        if not isinstance(option_index, int) or isinstance(option_index, bool):
            raise TypeError("option_index must be an integer")
        if option_index < 0 or option_index >= len(record.negative_answers):
            raise IndexError(f"Negative option index out of range: {option_index}")
        return record.negative_answers[option_index]

    def get_negative_view(self, index, option_index, query_view="original"):
        """Condition one official negative answer on the requested query view."""
        question, _ = self.get_query_pair(index, query_view)
        negative_answer = self._negative_answer(index, option_index)
        return self._tokenize(question, negative_answer)

    def get_mismatch_view(self, source_index, mismatch_question_index, answer_view):
        """Pair another fact's corresponding-view question with the source answer."""
        self._record(source_index)
        self._record(mismatch_question_index)
        if source_index == mismatch_question_index:
            raise ValueError("A mismatch pair cannot use its own question")
        answer_view = self._validate_view_name(answer_view)
        _, source_answer = self.get_query_pair(source_index, answer_view)
        mismatch_question, _ = self.get_query_pair(
            mismatch_question_index, answer_view
        )
        return self._tokenize(mismatch_question, source_answer)

    def get_shared_fake_views(self, index, option_index):
        """Use one selected official fake answer for both official query views."""
        fake_answer = self._negative_answer(index, option_index)
        record = self._record(index)
        return {
            "original": self._tokenize(record.original_query, fake_answer),
            "paraphrase": self._tokenize(record.paraphrased_query, fake_answer),
        }

    def __len__(self):
        return len(self._audit_records)

    def __getitem__(self, index):
        item = {
            "original": self.get_query_view(index, "original"),
            "paraphrase": self.get_query_view(index, "paraphrase"),
        }
        if self.include_negative_answers:
            item["negative_answers"] = {
                f"option_{option_index}": self.get_negative_view(
                    index, option_index, "original"
                )
                for option_index in range(self.expected_num_negative_answers)
            }
            item["negative_answers_para"] = {
                f"option_{option_index}": self.get_negative_view(
                    index, option_index, "paraphrase"
                )
                for option_index in range(self.expected_num_negative_answers)
            }
        return item

    @property
    def sample_ids(self):
        """Return stable IDs in canonical dataset row order."""
        return tuple(record.sample_id for record in self._audit_records)

    def get_audit_record(self, index):
        """Return immutable raw fields for provenance and method-specific setup."""
        return self._record(index)
