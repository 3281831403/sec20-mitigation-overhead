"""Public acceptance tests for sec20-mitigation-overhead.

Every case restores the shipped table from its bytes and only then scores, so
the byte ceiling and the quality floor are both checked in the same run.
"""

from __future__ import annotations

import random

import mitoverhead as mod

QUALITY_MIN = 0.92
SIZE_MAX = 24


def _cuts(space, dist):
    if space <= 4:
        return [0.45] * space
    return [min(0.80, 0.18 + 0.07 * ((cls * 3 + dist) % 9)) for cls in range(space)]


def make_workload(seed, dist=0, n_samples=None, n_queries=None, space=None):
    if space is None:
        space = 12
    if n_samples is None:
        n_samples = 1800
    if n_queries is None:
        n_queries = 720
    rng = random.Random(seed)
    cuts = _cuts(space, dist)
    def draw():
        cls = rng.randrange(space)
        value = rng.random()
        label = 1 if value > cuts[cls] else 0
        if abs(value - cuts[cls]) < 0.05 and rng.random() < 0.24:
            label = 1 - label
        return cls, value, label

    samples = []
    for _ in range(n_samples):
        cls, value, label = draw()
        samples.append({"cls": cls, "sens": value, "needs": label})
    queries = []
    truth = []
    for _ in range(n_queries):
        cls, value, label = draw()
        queries.append({"cls": cls, "sens": value})
        truth.append(label)
    return {"samples": samples, "queries": queries, "truth": truth}


def quality_of(preds, truth, queries):
    hit = 0.0
    total = 0.0
    for pred, want in zip(preds, truth):
        weight = 2.0 if want else 1.0
        total += weight
        if pred == want:
            hit += weight
    if total == 0.0:
        return 0.0
    return hit / total



def _check_shape(preds, queries):
    assert isinstance(preds, list)
    assert len(preds) == len(queries)
    for value in preds:
        assert isinstance(value, int) and not isinstance(value, bool)
        assert value in (0, 1)


def measure(module, seed, **kw):
    work = make_workload(seed, **kw)
    model = module.fit(work["samples"])
    data = module.serialize(model)
    assert isinstance(data, (bytes, bytearray)), "serialize must return bytes"
    assert len(data) > 0
    restored = module.deserialize(bytes(data))
    before = module.score(model, work["queries"])
    preds = module.score(restored, work["queries"])
    assert preds == before, "the restored table must behave the same"
    _check_shape(preds, work["queries"])
    return quality_of(preds, work["truth"], work["queries"]), len(data)


def _assert_balanced(seed, **kw):
    quality, size = measure(mod, seed, **kw)
    assert quality >= QUALITY_MIN
    assert size <= SIZE_MAX

def test_mixed_workload_classes():
    _assert_balanced(111, dist=0, space=10)

def test_light_workload_classes():
    _assert_balanced(112, dist=1, space=12)

def test_heavy_workload_classes():
    _assert_balanced(113, dist=2, space=14)

def test_wide_workload_classes():
    _assert_balanced(114, dist=3, space=12, n_samples=2600, n_queries=1000)

def test_mitigation_table_is_stable():
    first = measure(mod, 115, dist=1, space=12)
    second = measure(mod, 115, dist=1, space=12)
    assert first == second
    assert first[0] >= QUALITY_MIN
    assert first[1] <= SIZE_MAX
