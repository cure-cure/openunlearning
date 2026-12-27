"""In-memory, weights-only KLUE checkpoints for local storage.

The payload stores current values of every FFN column touched so far. It is
standalone relative to the immutable base model: load base, then overwrite the
recorded columns. No model-sized temporary file is created locally.
"""

from __future__ import annotations

import hashlib
import io
from datetime import datetime, timezone
from typing import Dict, Mapping

import torch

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
