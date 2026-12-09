"""Mitigation trigger (per-class build).

Each workload class gets its own trigger point, fitted on that class's
samples with the same protection-weighted score the fleet is judged on.
The serialized table is one byte per class plus a fleet-wide fallback
trigger for classes never seen during fitting, well under the 24-byte
ceiling for any realistic class count.
"""

from __future__ import annotations

_MAGIC = b"MO1"


def _value(rows, cut):
    hit = 0.0
    total = 0.0
    for value, label in rows:
        pred = 1 if value > cut else 0
        weight = 2.0 if label else 1.0
        total += weight
        if pred == label:
            hit += weight
    return hit / total if total else 0.0


def _best_cut(rows):
    best_cut = 1.0
    best_value = -1.0
    for step in range(0, 65):
        cut = step / 64.0
        value = _value(rows, cut)
        if value > best_value:
            best_value = value
            best_cut = cut
    return best_cut


def fit(samples):
    rows_by_cls = {}
    all_rows = []
    for sample in samples:
        row = (float(sample["sens"]), 1 if sample["needs"] else 0)
        all_rows.append(row)
        rows_by_cls.setdefault(int(sample["cls"]), []).append(row)
    fallback = _best_cut(all_rows)
    n_cls = max(rows_by_cls) + 1 if rows_by_cls else 0
    cuts = []
    for cls in range(n_cls):
        rows = rows_by_cls.get(cls)
        cuts.append(_best_cut(rows) if rows else fallback)
    return {
        "cuts": [int(round(cut * 255)) for cut in cuts],
        "fallback": int(round(fallback * 255)),
    }


def _cut_for(model, cls):
    cuts = model["cuts"]
    if 0 <= cls < len(cuts):
        return cuts[cls] / 255.0
    return model["fallback"] / 255.0


def score(model, queries):
    return [1 if float(q["sens"]) > _cut_for(model, int(q["cls"])) else 0 for q in queries]


def serialize(model):
    return _MAGIC + bytes(model["cuts"]) + bytes([int(model["fallback"])])


def deserialize(data):
    if not data.startswith(_MAGIC) or len(data) < len(_MAGIC) + 1:
        raise ValueError("bad mitigation table")
    body = data[len(_MAGIC):]
    return {"cuts": list(body[:-1]), "fallback": body[-1]}
