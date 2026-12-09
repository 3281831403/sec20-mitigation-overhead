"""Per-class mitigation trigger table.

The shipped build used one fleet-wide sensitivity cut for every workload
class.  That is exact for a single-class fleet (quality ~0.97) but a fleet
with several classes has very different sensitivity boundaries: one shared
cut under-protects the sensitive classes and over-locks the lenient ones.

This build answers the trigger question with a tiny table keyed by workload
class: each class owns one threshold byte ``b`` with
``cut = b / 255`` and strong mitigation is requested when
``sens > cut``.  The serialized table is exactly the sequence of per-class
bytes -- one byte per class, no header -- so its size equals the number of
classes and stays at or below the 24-byte ceiling for the supported fleet
(up to 24 classes).  Fitting maximizes the same weighted acceptance score
used by the tests (a missed "needs protection" label weighs twice as much as
a false alarm), which keeps the security side exhaustive while each class
gets its own, correctly placed trigger.
"""

from __future__ import annotations

#: Byte value 255 decodes to cut 1.0 (the "never trigger" end of the grid);
#: byte 0 decodes to cut 0.0 (the "always trigger" end).  This is the same
#: byte<->cut convention the original single-cut table used.
_SCALE = 255


def _group_by_class(samples):
    grouped = {}
    for sample in samples:
        cls = int(sample["cls"])
        sens = float(sample["sens"])
        needs = 1 if sample["needs"] else 0
        grouped.setdefault(cls, []).append((sens, needs))
    return grouped


def _best_threshold_byte(rows):
    """Return the threshold byte maximizing weighted correctness on ``rows``.

    The scoring weights a correct/incorrect decision by ``2`` when the true
    label is "needs strong mitigation" and by ``1`` otherwise, exactly as
    ``tests.test_public.quality_of`` does.  Candidate bytes are scanned in
    ascending order and the winner is replaced only on a strictly better
    score, so an exact tie resolves to the *lower* cut -- i.e. the
    security-conservative choice that triggers strong mitigation sooner.
    """
    best_byte = 0
    best_hits = -1
    for byte in range(_SCALE + 1):
        cut = byte / _SCALE
        hits = 0
        for value, needs in rows:
            pred = 1 if value > cut else 0
            if pred == needs:
                hits += 2 if needs else 1
        if hits > best_hits:
            best_hits = hits
            best_byte = byte
    return best_byte


def fit(samples):
    """Fit one sensitivity threshold byte per workload class.

    Classes are indexed ``0 .. n_classes-1`` as produced by the workload
    generator.  A class that happens to have no labelled sample inherits a
    fleet-wide fallback byte so scoring stays defined.
    """
    grouped = _group_by_class(samples)
    if not grouped:
        # No evidence at all: the security-safe end of the grid triggers on
        # every positive sensitivity value.
        return {"cuts": [0]}

    n_classes = max(grouped) + 1

    fallback = None
    missing = any(cls not in grouped for cls in range(n_classes))
    if missing:
        all_rows = [row for rows in grouped.values() for row in rows]
        fallback = _best_threshold_byte(all_rows)

    cuts = []
    for cls in range(n_classes):
        rows = grouped.get(cls)
        if rows:
            cuts.append(_best_threshold_byte(rows))
        else:
            cuts.append(fallback)
    return {"cuts": cuts}


def score(model, queries):
    """Return 0/1 strong-mitigation decisions for each query.

    Decision for class ``c`` with sensitivity ``s`` is
    ``1 iff s > cuts[c] / 255``.  Only data carried by the model is used, so
    a serialized-and-restored table reproduces the fitted model's decisions
    exactly.
    """
    cuts = model["cuts"]
    last = len(cuts) - 1
    preds = []
    for query in queries:
        cls = int(query["cls"])
        idx = cls if 0 <= cls <= last else last
        cut = cuts[idx] / _SCALE
        preds.append(1 if float(query["sens"]) > cut else 0)
    return preds


def serialize(model):
    """Encode the per-class table as one raw byte per class."""
    cuts = list(model["cuts"])
    if not cuts:
        raise ValueError("cannot serialize an empty mitigation table")
    for byte in cuts:
        byte = int(byte)
        if not 0 <= byte <= 255:
            raise ValueError("trigger threshold byte out of range: %r" % (byte,))
    return bytes(int(byte) for byte in cuts)


def deserialize(data):
    """Decode a table produced by :func:`serialize`.

    The raw byte sequence is the table itself: byte position ``c`` is the
    threshold for class ``c`` and the sequence length is the class count.
    """
    table = bytes(data)
    if not table:
        raise ValueError("bad mitigation table: empty")
    return {"cuts": list(table)}
