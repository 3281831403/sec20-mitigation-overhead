"""Mitigation trigger (current build).

One trigger point is fitted on the whole fleet and applied to every workload
class.  It is exact while the fleet runs a single class, but a fleet with many
classes has to live with one compromise trigger.
"""

from __future__ import annotations

_MAGIC = b"MO0"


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


def fit(samples):
    rows = [(float(sample["sens"]), 1 if sample["needs"] else 0) for sample in samples]
    best_cut = 1.0
    best_value = -1.0
    for step in range(0, 65):
        cut = step / 64.0
        value = _value(rows, cut)
        if value > best_value:
            best_value = value
            best_cut = cut
    return {"cut": int(round(best_cut * 255))}


def score(model, queries):
    cut = model["cut"] / 255.0
    return [1 if float(q["sens"]) > cut else 0 for q in queries]


def serialize(model):
    return _MAGIC + bytes([int(model["cut"])])


def deserialize(data):
    if not data.startswith(_MAGIC) or len(data) != len(_MAGIC) + 1:
        raise ValueError("bad mitigation table")
    return {"cut": data[len(_MAGIC)]}
