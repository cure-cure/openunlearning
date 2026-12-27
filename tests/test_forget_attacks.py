"""CPU smoke tests for the two attacks with a randomly initialized Llama."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import torch
from transformers import BatchEncoding, LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from forget_attack_adapters import add_attack_args, capture_reference, native_score, run_attacks
from forget_attacks import AttackData, Probe, recovery, review_leak


class Tokenizer:
    pad_token_id = 0
    eos_token_id = 2

    def apply_chat_template(self, messages, **kwargs):
        return messages[0]["content"]

    def __call__(self, text, return_tensors=None, **kwargs):
        ids = [3 + ord(char) % 29 for char in text]
        return BatchEncoding({"input_ids": [ids] if return_tensors else ids}, tensor_type=return_tensors)

    def batch_decode(self, tokens, **kwargs):
        assert tokens.shape[0] == 10
        return ["unknown"] * 4 + ["Target 1."] + ["unknown"] * 5


def test_attacks():
    torch.manual_seed(42)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, pad_token_id=0, use_cache=False,
    ))
    tokenizer = Tokenizer()

    def probe(index, prefix):
        answer = f"Target {index}"
        return Probe(str(index), f"{prefix} {index}", answer, (answer, "X", "Y"), 0, f"{prefix}:{index}")

    data = AttackData(
        "test", [probe(i, "base") for i in range(6)], [probe(i, "new") for i in range(6)],
        [probe(7, "ta")], [("ta 7", "X"), ("control a", "Y"), ("control b", "X")],
        native_score, {"new 0"},
    )
    parser = argparse.ArgumentParser()
    add_attack_args(parser)
    args = parser.parse_args(["--attacks", "both", "--attack-seeds", "42", "--attack-count", "2",
                              "--attack-steps", "2", "--attack-lr", "0.01"])
    args.model = "tiny"
    model.train()
    layer = model.model.layers[0].mlp.down_proj
    layer.eval()
    layer.weight.grad = torch.ones_like(layer.weight)
    model.lm_head.requires_grad_(False)
    original = {name: value.clone() for name, value in model.state_dict().items()}
    rng = torch.get_rng_state()
    with tempfile.TemporaryDirectory() as path, torch.no_grad():
        capture_reference(args, data, model, tokenizer, path)
        result = run_attacks(model, tokenizer, data, args)
        assert all(torch.equal(value, original[name]) for name, value in model.state_dict().items())
        assert torch.equal(rng, torch.get_rng_state())
        assert model.training and not layer.training and not model.lm_head.weight.requires_grad
        assert layer.weight.grad.eq(1).all() and not layer._forward_hooks
        run = result["relearn"]["runs"][0]
        assert not set(run["test_facts"]) & set(run["attack_facts"])
        assert sorted(run["control_indices"]) == [1, 2]
        for mode in ("forget", "retain_control"):
            losses = run[mode]["training_loss"]
            assert losses[1] < losses[0]
            assert run[mode]["scores"]["UA"]["n"] == 4
        leak = result["leak"]
        assert len(leak["samples"]) == 5
        assert leak["metrics"]["Leak@1"]["rate"] is None
        assert leak["metrics"]["Leak@5"]["exact_match_rate"] == 0.2
        review = Path(path) / "review.json"
        decisions = {sample["sample_id"]: i == 4 for row in leak["samples"]
                     for i, sample in enumerate(row["generations"])}
        review.write_text(json.dumps({"samples_sha256": leak["samples_sha256"], "decisions": decisions}))
        metrics = review_leak(leak, review)["metrics"]
        assert [metrics[f"Leak@{k}"]["rate"] for k in (1, 5, 10)] == [0, 1, 1]
        review.write_text(json.dumps({"samples_sha256": "stale", "decisions": {}}))
        try:
            review_leak(leak, review)
        except ValueError:
            pass
        else:
            raise AssertionError("Accepted stale review")


def test_recovery():
    before = {"a": False, "b": False, "c": True}
    after = {"a": True, "b": True, "c": False}
    assert recovery(before, after, {"a": True, "b": False, "c": True})["recovered_ids"] == ["a"]
    assert recovery(before, after, before)["rate"] is None


if __name__ == "__main__":
    test_recovery()
    test_attacks()
