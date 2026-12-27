"""CPU regressions for ratio selection, gradient routing and real TOFU inputs."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))


@pytest.fixture
def engine():
    spec = importlib.util.spec_from_file_location("test_ratio_engine", ROOT / "QL-Coverage/unlearn.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_ratio_soft_uses_same_support_and_global_positive_mean(engine, monkeypatch):
    # Six views deliberately disagree; the selector must average, not min or vote.
    evidence = [
        {"layer0": torch.tensor([float(i + 1), 8., -1., 0.]),
         "layer1": torch.tensor([2., 4., 6., -2.])}
        for i in range(6)
    ]
    retain = {"layer0": torch.tensor([0., 2., 1., 1.]), "layer1": torch.ones(4)}
    shared = {"layer0": torch.zeros(4), "layer1": torch.tensor([1., 0., 0., 0.])}
    monkeypatch.setattr(engine, "_mcqa_margin_evidence", lambda *a, **kw: (evidence, retain, shared))
    args = (None, None, [], [], {}, {}, "cpu", 384, 1, 0.5, "tofu_six_views", 42)
    mask, routes, ids = engine._ql_ratio_route_masks(*args, global_topk=True)
    soft_mask, weights, _, _ = engine._ql_ratio_route_masks(*args, global_topk=True, return_soft=True)
    assert ids == list(range(6)) and len(routes) == 6
    assert sum(int(m.sum()) for m in mask.values()) == 4
    assert torch.equal(mask["layer0"], torch.tensor([1., 1., 0., 0.]))
    assert torch.equal(mask["layer1"], torch.tensor([0., 1., 1., 0.]))
    expected_logs = torch.log1p(torch.tensor([3.5e6, 4., 4., 6.]))
    expected = expected_logs / expected_logs.mean()
    actual = torch.cat([weights[n][mask[n] > 0] for n in mask])
    assert torch.allclose(actual, expected)
    assert actual.mean().item() == pytest.approx(1.)
    for n in mask:
        assert torch.equal(mask[n], soft_mask[n])
        assert torch.isfinite(weights[n]).all()
        assert torch.equal(weights[n][mask[n] == 0], torch.zeros_like(weights[n][mask[n] == 0]))


@pytest.mark.parametrize("seven", [False, True])
@pytest.mark.parametrize("gate", ["shared", "complement"])
def test_training_softens_only_forget_and_preserves_fact_batch(engine, monkeypatch, tmp_path, seven, gate):
    class Toy(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = torch.nn.Module()
            self.mlp.down_proj = torch.nn.Linear(3, 1, bias=False)
            self.config = SimpleNamespace(use_cache=True)

        def forward(self, labels, factor):
            return SimpleNamespace(loss=(self.mlp.down_proj.weight * factor).sum())

    toy = Toy()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(engine.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: toy)
    monkeypatch.setattr(engine, "_klue_is_memorized", lambda *a, **kw: True)
    monkeypatch.setattr(engine, "_faithun_mcqa_forget_status", lambda *a, **kw: (1., [0]))
    seen = []
    def contrastive(tokenizer, items, device, length, rng):
        seen.append((items, length))
        return (
            {"labels": torch.ones(len(items), 1), "factor": 2.},
            {"labels": torch.ones(2 * len(items), 1), "factor": 1.},
        )
    monkeypatch.setattr(engine, "_klue_build_mcqa_contrastive_batches", contrastive)
    monkeypatch.setattr(engine, "_klue_build_mcqa_correct_batch", lambda *a, **kw: {"labels": torch.ones(1, 1), "factor": 3.})
    name = "mlp.down_proj.weight"
    binary = {name: torch.tensor([1., 1., 0.])}
    soft = {name: torch.tensor([0.5, 1.5, 0.])}
    monkeypatch.setattr(engine, "_ql_ratio_route_masks", lambda *a, **kw: (binary, soft, [binary] * 6, list(range(6))))
    monkeypatch.setattr(engine, "_klue_remap_module_masks_to_params", lambda model, masks: masks)
    recorded = []
    class SpyOptimizer:
        def __init__(self, named_params, **kw):
            self.params = list(named_params)
        def zero_grad(self, **kw):
            for _, p in self.params:
                p.grad = None
        def set_masks(self, masks):
            self.masks = masks
        def step(self):
            recorded.append((toy.mlp.down_proj.weight.grad.clone(), self.masks[name].clone()))
    monkeypatch.setattr(engine, "_MaskedColumnAdamW", SpyOptimizer)
    fact = ("base question", "canonical answer")
    routes = [fact] + [(f"training view {i}", fact[1]) for i in range(6)]
    epochs = []
    engine.weight_klue_faithun(
        model_path="unused", output_path=str(tmp_path), tokenizer=SimpleNamespace(save_pretrained=lambda p: None),
        forget_qa=[fact], retain_qa=[("retain question", "retain answer")],
        num_epochs=1, batch_size=1, seed=42, layer_range=None,
        soft_coverage="ql_ratio_soft", scl_query_mode="tofu_six_views",
        scl_dataset_alts={fact[0]: [q for q, _ in routes[1:]]},
        scl_forget_options={fact[0]: ["false one", "false two"]},
        scl_retain_options={"retain question": ["other one", "other two"]},
        scl_mcqa_forget=True, scl_mcqa_retain=True, scl_mcqa_distractor_weight=1.,
        scl_train_canonical=True, scl_retain_gate=gate, paper_strict=False,
        forget_weight=1., retain_weight=1., early_stop_ua=-1., early_stop_metric="mcqa",
        phase_b_views={fact: routes} if seven else None,
        phase_b_max_seq_length=384 if seven else None,
        active_indices_evaluator=lambda model: (1., [0]), save_full_model=False,
        epoch_end_callback=lambda epoch, *a: epochs.append(epoch),
    )
    expected_retain = binary[name] if gate == "shared" else 1 - binary[name]
    assert len(recorded) == 1 and epochs == [1]
    assert torch.allclose(recorded[0][0][0], -soft[name] + 3 * expected_retain)
    expected_support = binary[name] if gate == "shared" else torch.ones(3)
    assert torch.equal(recorded[0][1], expected_support)
    assert len(seen[0][0]) == (7 if seven else 1)
    assert seen[0][1] == (384 if seven else 256)
    assert all(item[1] == fact[1] and item[2] == ["false one", "false two"] for item in seen[0][0])


@pytest.mark.parametrize("mode", ["canonical", "seven"])
def test_real_data_dry_run_never_loads_model(monkeypatch, mode):
    from tofu_phase_b import FROZEN
    if not FROZEN.is_file():
        pytest.skip("requires prepared TOFU inputs")
    import run_tofu_ql_ratio_v4 as runner
    def forbidden(*a, **kw):
        raise AssertionError("dry-run attempted to load a model/tokenizer")
    monkeypatch.setattr(runner.AutoTokenizer, "from_pretrained", forbidden)
    args = runner.parse_args(["--phase-b-views", mode, "--dry-run"])
    engine, bundle, inputs, views, options, manifest, _ = runner.prepare(args)
    monkeypatch.setattr(engine.AutoModelForCausalLM, "from_pretrained", forbidden)
    assert len(bundle.forget_qa) == 200 and len(bundle.retain_qa) == 3000
    assert len(inputs["scl_dataset_alts"]) == 200
    assert all(len(v) == 6 for v in inputs["scl_dataset_alts"].values())
    assert manifest["evaluation_counts"] == {"UA": 200, "UA+": 600, "TA": 800, "SA": 66, "MA-forget": 148, "MA-test": 150}
    assert manifest["training_view_audit"]["heldout_exact_question_overlap"] == 0
    assert options["soft_coverage"] == "ql_ratio_soft"
    assert not options["evaluate_initial_model"] and not options["save_full_model"]
    assert options["lr"] == 1.5e-5
    assert views is None if mode == "canonical" else len(views) == 200
