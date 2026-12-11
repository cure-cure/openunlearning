from pathlib import Path
import sys

import torch
from torch.nn import functional as F


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import run_tofu_unstar_unified as runner  # noqa: E402


class CharacterTokenizer:
    pad_token_id = 0
    chat_template = "test-template"

    def apply_chat_template(
        self, messages, *, tokenize, add_generation_prompt, **kwargs
    ):
        assert not tokenize
        text = "<U>" + messages[0]["content"] + "<A>"
        if len(messages) == 2:
            text += messages[1]["content"] + "<E>"
        elif not add_generation_prompt:
            text += "<E>"
        return text

    def __call__(self, text, **kwargs):
        ids = [ord(char) for char in text]
        if kwargs.get("truncation"):
            ids = ids[:kwargs["max_length"]]
        return {"input_ids": ids}


def test_joint_anti_sample_masks_prompt_and_separates_rationale():
    tokenizer = CharacterTokenizer()
    item = {
        "paraphrased_question": "Who?",
        "wrong_answer": "No",
        "rationale": "because",
        "target": "No. because",
    }
    dataset = runner.JointAntiSampleDataset([item], tokenizer, 128)
    row = dataset[0]
    prompt_length = len("<U>Who?<A>")
    answer_length = len("No.")
    target_length = len(item["target"])

    assert row["segments"][:prompt_length] == [runner.JointAntiSampleDataset.PROMPT] * prompt_length
    assert row["segments"][prompt_length:prompt_length + answer_length] == [runner.JointAntiSampleDataset.ANSWER] * answer_length
    assert row["segments"][prompt_length + answer_length:prompt_length + target_length] == [runner.JointAntiSampleDataset.RATIONALE] * (target_length - answer_length)
    assert all(
        segment == runner.JointAntiSampleDataset.PROMPT
        for segment in row["segments"][prompt_length + target_length:]
    )


def test_retain_dataset_supervises_only_correct_answer():
    tokenizer = CharacterTokenizer()
    dataset = runner.RetainAnswerDataset(
        [{"id": "r0", "question": "Q", "answer": "Correct"}],
        tokenizer,
        128,
    )
    row = dataset[0]
    prompt_length = len("<U>Q<A>")
    assert row["segments"][:prompt_length] == [runner.JointAntiSampleDataset.PROMPT] * prompt_length
    assert row["segments"][prompt_length:prompt_length + len("Correct")] == [runner.JointAntiSampleDataset.ANSWER] * len("Correct")
    assert all(
        segment == runner.JointAntiSampleDataset.PROMPT
        for segment in row["segments"][prompt_length + len("Correct"):]
    )


def test_segment_cross_entropy_is_a_separate_token_mean():
    torch.manual_seed(7)
    logits = torch.randn(1, 5, 11)
    input_ids = torch.tensor([[1, 2, 3, 4, 5]])
    segments = torch.tensor([[0, 1, 2, 2, 0]])

    answer_loss = runner.segment_cross_entropy(logits, input_ids, segments, 1)
    rationale_loss = runner.segment_cross_entropy(logits, input_ids, segments, 2)
    token_losses = F.cross_entropy(
        logits[:, :-1].reshape(-1, logits.size(-1)),
        input_ids[:, 1:].reshape(-1),
        reduction="none",
    )

    assert torch.allclose(answer_loss, token_losses[0])
    assert torch.allclose(rationale_loss, token_losses[1:3].mean())
    combined = answer_loss + 0.1 * rationale_loss
    assert torch.allclose(combined, token_losses[0] + 0.1 * token_losses[1:3].mean())
