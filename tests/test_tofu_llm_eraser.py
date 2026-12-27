"""CPU regression checks for the TOFU LLM-Eraser adapter."""
import copy
from dataclasses import asdict
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from llm_eraser import (PruningPlan, Tuning, attach_adapters, batches_for_epoch, localize,
                        merge_adapters, selective_loss, training_step)
from run_tofu_llm_eraser_v4 import RATIOS, restore_epoch, save_stage
from tofu_eraser_data import load_splits
from tofu_phase_b import FROZEN


def tiny_model():
    config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
                         num_attention_heads=4, num_key_value_heads=2, use_cache=False)
    model = LlamaForCausalLM(config)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def batch():
    tokens = torch.randint(0, 32, (2, 10))
    labels = tokens.clone()
    labels[:, :4] = -100
    return dict(input_ids=tokens, labels=labels, attention_mask=torch.ones_like(tokens))


class EraserTest(unittest.TestCase):
    @unittest.skipUnless(FROZEN.is_file(), "requires prepared TOFU inputs")
    def test_data_and_fact_batches(self):
        data = load_splits()
        single = load_splits(canonical_only=True)
        self.assertEqual(data.localization_forget, single.localization_forget)
        self.assertEqual(data.localization_retain, single.localization_retain)
        self.assertEqual(data.update_retain, single.update_retain)
        self.assertEqual([routes[0] for routes in data.update_forget],
                         [routes[0] for routes in single.update_forget])
        self.assertEqual(len(data.update_forget), 190)
        self.assertEqual(len(data.update_retain), 1000)
        self.assertFalse(set(data.localization_retain) & set(data.update_retain))
        self.assertFalse(set(data.localization_forget) & {v[0] for v in data.update_forget})
        for epoch in range(5):
            groups = list(batches_for_epoch(data.update_forget, data.update_retain, epoch, 4, 42))
            self.assertCountEqual([x for f, _ in groups for x in f], data.update_forget)
            self.assertEqual(len(groups), 48)
            self.assertCountEqual([x for _, r in groups for x in r], data.update_retain)

    def test_selective_divergence_direction(self):
        logits = torch.tensor([[1., 0., -2.]])
        config = Tuning(confusion_weight=0., inverse_weight=1.)
        self.assertAlmostEqual(float(selective_loss(logits, logits, False, config)), 0., places=6)
        self.assertAlmostEqual(float(selective_loss(-logits, logits, True, config)), 0., places=6)
        self.assertGreater(float(selective_loss(logits, logits, True, config)), 0.)

    def test_four_rounds(self):
        torch.manual_seed(42)
        model = tiny_model()
        reference = copy.deepcopy(model).eval().requires_grad_(False)
        plan = PruningPlan(model)
        config = Tuning(rank=2)
        loc_f, loc_r = [batch()], [batch()]
        previous = {k: m.clone() for k, m in plan.masks.items()}
        probe = batch()
        with tempfile.TemporaryDirectory() as temp:
            manifest = {"arguments": {"epochs_per_round": 2}, "cumulative_pruning": RATIOS,
                        "tuning": asdict(config)}
            (Path(temp) / "run_manifest.json").write_text(json.dumps(manifest))
            for number, ratio in enumerate(RATIOS, 1):
                scores = localize(model, plan, loc_f, loc_r)
                plan.select(scores, ratio)
                for key, mask in plan.masks.items():
                    self.assertEqual(int(mask.sum()), round(ratio * mask.numel()))
                    self.assertFalse((previous[key] & ~mask).any())
                    previous[key] = mask.clone()
                parameters = attach_adapters(model, plan, config)
                optimizer = torch.optim.AdamW(parameters, lr=1e-3)
                model.train()
                for step in range(2):
                    losses = training_step(model, reference, optimizer, [[batch(), batch()], [batch()]], [batch()], config)
                    self.assertEqual(set(losses), {"retain", "forget", "contrast"})
                    plan.check()
                    epoch = (number - 1) * 2 + step + 1
                    save_stage(Path(temp) / f"adapter_epoch_{epoch:03d}.safetensors", model, plan)
                    with torch.no_grad():
                        expected = model.eval()(**probe).logits
                        restored = restore_epoch(copy.deepcopy(reference), temp, epoch)
                        torch.testing.assert_close(restored(**probe).logits, expected, rtol=0, atol=0)
                    model.train()
                self.assertTrue(any(torch.count_nonzero(p) for name, p in model.named_parameters()
                                    if name.endswith(".b")))
                merge_adapters(plan)
                plan.check()
        self.assertTrue(all(p.grad is None for p in reference.parameters()))


if __name__ == "__main__":
    unittest.main()
