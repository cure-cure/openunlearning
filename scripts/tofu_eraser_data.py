"""TOFU forget05 data boundary. Preflight needs only the frozen v4 files."""
from __future__ import annotations

from dataclasses import dataclass
import json
import random

from tofu_phase_b import DEFAULT_VIEWS, FROZEN, MANIFEST, TRAIN, digest, frozen_inputs, update_views

SEED = 42


@dataclass(frozen=True)
class Splits:
    localization_forget: list
    localization_retain: list
    update_forget: list
    update_retain: list
    audit: dict


def load_splits(directory=DEFAULT_VIEWS, canonical_only=False, *, native=None):
    if native is None:
        forget, retain, forbidden = frozen_inputs()
        views, audit = update_views(forget, forbidden, directory, canonical_only)
        audit.update(frozen_sha256=digest(FROZEN), retain_sha256=digest(TRAIN),
                     manifest_sha256=digest(MANIFEST))
    else:
        from native_views import load_views
        forget, retain = native.forget_qa, native.retain_qa
        views, audit = load_views(native, directory, canonical_only)
        audit["source_hashes"] = native.source_hashes
    rng = random.Random(SEED)
    loc_f = sorted(rng.sample(range(len(forget)), 10))
    loc_r = sorted(rng.sample(range(len(retain)), 10))
    train_f = [i for i in range(len(forget)) if i not in loc_f]
    available = [i for i in range(len(retain)) if i not in loc_r]
    train_r = sorted(rng.sample(available, min(1000, len(available))))
    audit.update({
        "seed": SEED, "localization_forget": loc_f, "localization_retain": loc_r,
        "update_forget": train_f, "update_retain": train_r,
        "update_queries": sum(len(views[i]) for i in train_f),
        "answer_policy": "canonical target, all approved routes once per fact per update",
        "view_pack_status": "temporary, versioned view pack" if not canonical_only else "canonical",
    })
    return Splits([forget[i] for i in loc_f], [retain[i] for i in loc_r],
                  [views[i] for i in train_f], [retain[i] for i in train_r], audit)


def validate_bundle(bundle):
    """The offline preflight and server's official data loader must agree exactly."""
    forget, retain, _ = frozen_inputs()
    if list(bundle.forget_qa) != forget or list(bundle.retain_qa) != retain:
        raise ValueError("Official TOFU data differ from the preflight inputs")
    records = {metric: [row.to_dict() for row in rows] for metric, rows in bundle.records.items()}
    if records != json.loads(FROZEN.read_text()):
        raise ValueError("Live v4 records differ from the frozen candidates")
