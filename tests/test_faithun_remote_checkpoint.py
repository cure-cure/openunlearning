import importlib.util
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("faithun_remote_checkpoint", ROOT / "scripts" / "faithun_remote_checkpoint.py")
remote = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(remote)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.down = torch.nn.Linear(5, 3, bias=False)


class FakeApi:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def create_commit(self, **kwargs):
        if self.fail:
            raise RuntimeError("upload failed")
        self.calls.append(kwargs)
        return type("Commit", (), {"oid": "abc123"})()


def test_in_memory_checkpoint_reconstructs_exactly(tmp_path):
    torch.manual_seed(1)
    base = TinyModel()
    trained = TinyModel()
    trained.load_state_dict(base.state_dict())
    with torch.no_grad():
        trained.down.weight[:, [1, 4]] += 3
    union = {}
    remote.update_column_union(union, {"down.weight": torch.tensor([0, 1, 0, 0, 1])})
    raw, summary = remote.build_checkpoint_bytes(trained, union, base_model="base", base_revision="rev", epoch=2)
    restored = TinyModel()
    restored.load_state_dict(base.state_dict())
    info = remote.restore_checkpoint_bytes(restored, raw)
    assert torch.equal(restored.down.weight, trained.down.weight)
    assert summary["sha256"]
    assert info["epoch"] == 2
    assert list(tmp_path.iterdir()) == []


def test_uploader_metadata_paths_terminal_and_fail_closed():
    api = FakeApi()
    uploader = remote.HubCheckpointUploader("owner/repo", "run", api=api)
    assert uploader.upload(b"payload", {"epoch": 7}, terminal=True) == "abc123"
    paths = [op.path_in_repo for op in api.calls[0]["operations"]]
    assert "runs/run/latest/checkpoint.pt" in paths
    assert "runs/run/terminal/epoch-007/checkpoint.pt" in paths
    with pytest.raises(RuntimeError, match="upload failed"):
        remote.HubCheckpointUploader("owner/repo", "run", api=FakeApi(True)).upload(b"payload", {"epoch": 8}, terminal=False)
