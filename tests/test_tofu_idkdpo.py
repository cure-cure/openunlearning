from pathlib import Path
import hashlib
import random
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import run_tofu_gradient_unified as runner  # noqa: E402


def test_frozen_idk_pool_is_complete_unique_and_mirrored():
    path = ROOT / "data" / "tofu_idkdpo_v1" / "idk_responses.txt"
    source = ROOT / "PERMU-main" / "data" / "idontknow.jsonl"
    responses = runner.load_idk_responses(path)
    assert len(responses) == 100
    assert len(set(responses)) == 100
    assert hashlib.sha256(path.read_bytes()).digest() == hashlib.sha256(source.read_bytes()).digest()
    assert all(response.endswith((".", "?")) for response in responses)


def test_idk_sampling_is_seeded_uniform_with_replacement():
    responses = ("a", "b", "c")
    first = runner.sample_idk_responses(responses, 12, random.Random(42))
    second = runner.sample_idk_responses(responses, 12, random.Random(42))
    assert first == second
    assert len(first) == 12
    assert set(first) == set(responses)
    with pytest.raises(ValueError):
        runner.sample_idk_responses((), 1, random.Random(42))
    with pytest.raises(ValueError):
        runner.sample_idk_responses(responses, -1, random.Random(42))


def test_idkdpo_defaults_match_open_unlearning_configuration():
    defaults = runner.METHOD_DEFAULTS["idkdpo"]
    assert defaults == {
        "learning_rate": 1e-5,
        "beta": 0.1,
        "gamma": 1.0,
        "alpha": 1.0,
    }
