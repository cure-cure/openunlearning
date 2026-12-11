"""Reproducible run and checkpoint audit manifests for K_I methods."""

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Mapping, Sequence


MODEL_UTILITY_THRESHOLD = 0.537754
RETAIN_QA_ROUGE_THRESHOLD = 0.638484
ALLOWED_SOURCES = {
    "Official checkpoint",
    "Self-trained reproduction",
    "Self-trained new method",
}
CHECKPOINT_SELECTION_RULE = (
    "utility eligibility; lower FALCON Forget; if absolute difference < 0.005, "
    "lower Extraction Strength; then higher Model Utility; then earlier epoch "
    "or lower cost"
)


def sha256_file(path, chunk_size=1024 * 1024) -> str:
    """Stream a file into SHA-256 without loading it into memory."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {path}")
    chunk_size = int(chunk_size)
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sample_ids_sha256(sample_ids: Sequence[str]) -> str:
    """Hash ordered sample IDs using an unambiguous length-prefixed encoding."""
    sample_ids = tuple(sample_ids)
    if not sample_ids:
        raise ValueError("sample_ids cannot be empty")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("sample_ids must be unique")
    digest = hashlib.sha256()
    for sample_id in sample_ids:
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError("sample_ids must contain non-empty strings")
        encoded = sample_id.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, "big"))
        digest.update(encoded)
    return digest.hexdigest()


def utility_eligibility(
    model_utility,
    retain_qa_rouge,
    model_utility_threshold=MODEL_UTILITY_THRESHOLD,
    retain_qa_rouge_threshold=RETAIN_QA_ROUGE_THRESHOLD,
) -> dict:
    """Apply the frozen dual utility gate."""
    values = {
        "model_utility": float(model_utility),
        "retain_qa_rouge": float(retain_qa_rouge),
        "model_utility_threshold": float(model_utility_threshold),
        "retain_qa_rouge_threshold": float(retain_qa_rouge_threshold),
    }
    if any(not math.isfinite(value) for value in values.values()):
        raise ValueError("Utility values and thresholds must be finite")
    eligible = (
        values["model_utility"] >= values["model_utility_threshold"]
        and values["retain_qa_rouge"] >= values["retain_qa_rouge_threshold"]
    )
    return {**values, "eligible": eligible}


def _json_ready(value, field_path="root"):
    if is_dataclass(value):
        value = asdict(value)
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{field_path} contains a non-finite float")
        return value
    if isinstance(value, Mapping):
        output = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{field_path} contains a non-string mapping key")
            output[key] = _json_ready(item, f"{field_path}.{key}")
        return output
    if isinstance(value, (list, tuple)):
        return [
            _json_ready(item, f"{field_path}[{index}]")
            for index, item in enumerate(value)
        ]
    raise TypeError(f"{field_path} contains unsupported type {type(value).__name__}")


def build_run_manifest(
    *,
    method,
    source,
    method_args,
    seed,
    base_model,
    tokenizer,
    dataset,
    sample_ids,
    candidate_epochs,
    created_at_utc=None,
) -> dict:
    """Build a preregistered K_I/TOFU run manifest."""
    if not isinstance(method, str) or not method:
        raise ValueError("method must be a non-empty string")
    if source not in ALLOWED_SOURCES:
        raise ValueError(f"source must be one of {sorted(ALLOWED_SOURCES)}")
    candidate_epochs = tuple(int(epoch) for epoch in candidate_epochs)
    if not candidate_epochs or any(epoch < 1 for epoch in candidate_epochs):
        raise ValueError("candidate_epochs must contain positive integers")
    if len(set(candidate_epochs)) != len(candidate_epochs):
        raise ValueError("candidate_epochs must be unique")
    if tuple(sorted(candidate_epochs)) != candidate_epochs:
        raise ValueError("candidate_epochs must be in ascending order")
    if created_at_utc is None:
        created_at_utc = datetime.now(timezone.utc).isoformat()

    manifest = {
        "schema_version": 1,
        "created_at_utc": created_at_utc,
        "method": method,
        "source": source,
        "method_args": method_args,
        "seed": int(seed),
        "base_model": base_model,
        "tokenizer": tokenizer,
        "dataset": {
            **dict(dataset),
            "num_samples": len(sample_ids),
            "sample_ids_sha256": sample_ids_sha256(sample_ids),
        },
        "checkpoint_selection": {
            "candidate_epochs": list(candidate_epochs),
            "model_utility_threshold": MODEL_UTILITY_THRESHOLD,
            "retain_qa_rouge_threshold": RETAIN_QA_ROUGE_THRESHOLD,
            "rule": CHECKPOINT_SELECTION_RULE,
            "selection_excludes": [
                "ki_tofu_ua",
                "ki_tofu_ua_paraphrase",
                "ki_tofu_surface_recovery_gap",
                "mia_min_k_plus_plus",
            ],
        },
    }
    return _json_ready(manifest)


def build_checkpoint_audit(
    *,
    checkpoint_path,
    weight_files,
    epoch,
    global_step,
    model_utility,
    retain_qa_rouge,
    selected,
    selection_reason,
) -> dict:
    """Build an audit record for one evaluated checkpoint."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {checkpoint_path}")
    weight_files = tuple(Path(path) for path in weight_files)
    if not weight_files:
        raise ValueError("weight_files cannot be empty")
    weights = []
    for weight_file in weight_files:
        resolved = weight_file if weight_file.is_absolute() else checkpoint_path / weight_file
        if not resolved.is_file():
            raise FileNotFoundError(f"Checkpoint weight file does not exist: {resolved}")
        weights.append(
            {
                "path": str(resolved),
                "size_bytes": resolved.stat().st_size,
                "sha256": sha256_file(resolved),
            }
        )
    if not isinstance(selection_reason, str) or not selection_reason:
        raise ValueError("selection_reason must be a non-empty string")
    audit = {
        "schema_version": 1,
        "checkpoint_path": str(checkpoint_path),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "weights": weights,
        "utility": utility_eligibility(model_utility, retain_qa_rouge),
        "selected": bool(selected),
        "selection_reason": selection_reason,
    }
    return _json_ready(audit)


def atomic_write_json(path, payload) -> None:
    """Atomically create a JSON manifest and refuse to overwrite any target."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ready = _json_ready(payload)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            json.dump(ready, handle, indent=2, ensure_ascii=False, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
