"""In-memory, weights-only KLUE checkpoints for Hugging Face Hub.

The payload stores current values of every FFN column touched so far. It is
standalone relative to the immutable base model: load base, then overwrite the
recorded columns. No model-sized temporary file is created locally.
"""

from __future__ import annotations

import hashlib
import io
import json
from datetime import datetime, timezone
from typing import Dict, Mapping, Optional

import torch
from huggingface_hub import CommitOperationAdd, HfApi

FORMAT = "faithun-klue-column-checkpoint-v1"


def update_column_union(column_union: Dict[str, torch.Tensor], masks: Mapping[str, torch.Tensor]) -> None:
    """Accumulate every column selected by a KLUE gradient mask."""
    for name, mask in masks.items():
        selected = mask.detach().reshape(-1).to(device="cpu").ne(0)
        previous = column_union.get(name)
        column_union[name] = selected if previous is None else previous.logical_or(selected)


def build_checkpoint_bytes(model, column_union: Mapping[str, torch.Tensor], *, base_model: str, base_revision: str, epoch: int) -> tuple[bytes, dict]:
    """Serialize selected current columns directly to bytes."""
    named = dict(model.named_parameters())
    tensors = {}
    total_values = 0
    for name in sorted(column_union):
        if name not in named:
            raise KeyError(f"checkpoint mask has no matching parameter: {name}")
        param = named[name]
        columns = torch.nonzero(column_union[name], as_tuple=False).reshape(-1)
        if param.ndim != 2 or param.shape[1] != column_union[name].numel():
            raise ValueError(f"unsupported checkpoint shape for {name}: parameter={tuple(param.shape)} mask={column_union[name].numel()}")
        values = param.detach()[:, columns.to(param.device)].to(device="cpu").contiguous()
        tensors[name] = {"columns": columns.to(dtype=torch.int32), "values": values}
        total_values += values.numel()
    payload = {
        "format": FORMAT,
        "base_model": base_model,
        "base_revision": base_revision,
        "epoch": int(epoch),
        "tensors": tensors,
    }
    buffer = io.BytesIO()
    torch.save(payload, buffer)
    raw = buffer.getvalue()
    summary = {
        "format": FORMAT,
        "base_model": base_model,
        "base_revision": base_revision,
        "epoch": int(epoch),
        "tensor_count": len(tensors),
        "stored_values": total_values,
        "payload_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
        "resume_semantics": "weights-only model restoration; optimizer state is not stored",
    }
    return raw, summary


def restore_checkpoint_bytes(model, raw: bytes) -> dict:
    """Apply a checkpoint to an already loaded immutable base model."""
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if payload.get("format") != FORMAT:
        raise ValueError(f"unsupported checkpoint format: {payload.get('format')!r}")
    named = dict(model.named_parameters())
    with torch.no_grad():
        for name, item in payload["tensors"].items():
            param = named[name]
            columns = item["columns"].to(device=param.device, dtype=torch.long)
            values = item["values"].to(device=param.device, dtype=param.dtype)
            param[:, columns] = values
    return {key: payload[key] for key in ("format", "base_model", "base_revision", "epoch")}


class HubCheckpointUploader:
    """Fail-closed uploader: upload errors are intentionally not swallowed."""

    def __init__(self, repo_id: str, run_id: str, api: Optional[HfApi] = None):
        self.repo_id = repo_id
        self.run_id = run_id
        self.api = api or HfApi()

    def upload(self, raw: bytes, metadata: dict, *, terminal: bool) -> str:
        metadata = dict(metadata)
        metadata["uploaded_at"] = datetime.now(timezone.utc).isoformat()
        metadata_raw = json.dumps(metadata, ensure_ascii=False, indent=2).encode("utf-8")
        operations = [
            CommitOperationAdd(path_in_repo=f"runs/{self.run_id}/latest/checkpoint.pt", path_or_fileobj=io.BytesIO(raw)),
            CommitOperationAdd(path_in_repo=f"runs/{self.run_id}/latest/metadata.json", path_or_fileobj=io.BytesIO(metadata_raw)),
        ]
        if terminal:
            epoch = int(metadata["epoch"])
            operations.extend([
                CommitOperationAdd(path_in_repo=f"runs/{self.run_id}/terminal/epoch-{epoch:03d}/checkpoint.pt", path_or_fileobj=io.BytesIO(raw)),
                CommitOperationAdd(path_in_repo=f"runs/{self.run_id}/terminal/epoch-{epoch:03d}/metadata.json", path_or_fileobj=io.BytesIO(metadata_raw)),
            ])
        commit = self.api.create_commit(
            repo_id=self.repo_id,
            repo_type="model",
            operations=operations,
            commit_message=f"KLUE {self.run_id}: epoch {int(metadata['epoch'])}" + (" terminal" if terminal else ""),
        )
        return commit.oid
