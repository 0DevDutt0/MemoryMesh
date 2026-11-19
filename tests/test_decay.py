from __future__ import annotations

import datetime
import math

from memorymesh.memory.decay import compute_decay_score
from memorymesh.schemas.memory import MemoryCreate

# ── Unit tests for compute_decay_score ───────────────────────────────────────


def test_fresh_memory_has_high_score():
    score = compute_decay_score(
        importance=0.5,
        access_count=0,
        last_accessed=datetime.datetime.now(datetime.UTC),
        memory_type="episodic",
        decay_rate=0.1,
    )
    assert score > 0.95, f"Expected >0.95 for fresh memory, got {score}"


def test_old_memory_has_low_score():
    old = datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=60)
    score = compute_decay_score(
        importance=0.3,
        access_count=0,
        last_accessed=old,
        memory_type="episodic",
        decay_rate=0.1,
    )
    assert score < 0.5, f"Expected <0.5 for 60-day-old memory, got {score}"


def test_procedural_decays_slower_than_episodic():
    old = datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=14)
    kwargs = {"importance": 0.5, "access_count": 2, "last_accessed": old, "decay_rate": 0.1}
    ep = compute_decay_score(**kwargs, memory_type="episodic")
    proc = compute_decay_score(**kwargs, memory_type="procedural")
    assert proc > ep, "Procedural memories should decay slower than episodic"


def test_semantic_decays_slower_than_episodic():
    old = datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=14)
    kwargs = {"importance": 0.5, "access_count": 0, "last_accessed": old, "decay_rate": 0.1}
    ep = compute_decay_score(**kwargs, memory_type="episodic")
    sem = compute_decay_score(**kwargs, memory_type="semantic")
    assert sem > ep


def test_preference_decays_slower_than_episodic():
    old = datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=14)
    kwargs = {"importance": 0.5, "access_count": 0, "last_accessed": old, "decay_rate": 0.1}
    ep = compute_decay_score(**kwargs, memory_type="episodic")
    pref = compute_decay_score(**kwargs, memory_type="preference")
    assert pref > ep


def test_high_importance_slows_decay():
    old = datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=7)
    kwargs = {"access_count": 0, "last_accessed": old, "memory_type": "episodic", "decay_rate": 0.1}
    low = compute_decay_score(importance=0.1, **kwargs)
    high = compute_decay_score(importance=0.9, **kwargs)
    assert high > low, "High importance should slow decay"


def test_access_count_boosts_retention():
    now = datetime.datetime.now(datetime.UTC)
    kwargs = {
        "importance": 0.5,
        "last_accessed": now - datetime.timedelta(days=7),
        "memory_type": "episodic",
        "decay_rate": 0.1,
        "now": now,
    }
    low = compute_decay_score(access_count=0, **kwargs)
    high = compute_decay_score(access_count=50, **kwargs)
    assert high > low


def test_score_is_between_0_and_1():
    for days_ago in [0, 1, 7, 30, 90, 365]:
        dt = datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=days_ago)
        score = compute_decay_score(0.5, 5, dt, "episodic", 0.1)
        assert 0.0 <= score <= 1.0, f"Score {score} out of range for {days_ago} days"


def test_decay_formula_matches_expected():
    """Verify the formula: R = exp(-t / S) where S = (1/lambda) * multiplier * (1+imp) * (1+log1p(n)*0.5)"""
    lam = 0.1
    imp = 0.5
    access = 4
    days = 10.0
    multiplier = 1.0  # episodic
    S = (1.0 / lam) * multiplier * (1.0 + imp) * (1.0 + math.log1p(access) * 0.5)
    expected = math.exp(-days / S)
    last = datetime.datetime.now(datetime.UTC) - datetime.timedelta(days=days)
    actual = compute_decay_score(imp, access, last, "episodic", lam)
    assert abs(actual - expected) < 0.01


# ── Integration tests for DecayEngine ────────────────────────────────────────


async def test_decay_engine_run_once_updates_scores(store, decay_engine):
    m = await store.create(MemoryCreate(content="decay test memory", agent_id="d1"))
    assert m.decay_score == 1.0

    count = await decay_engine.run_once()
    assert count >= 1

    updated = await store.get_by_id(m.id)
    assert updated is not None
    assert 0.0 <= updated.decay_score <= 1.0


async def test_decay_engine_run_once_returns_count(store, decay_engine):
    for i in range(3):
        await store.create(MemoryCreate(content=f"d{i}", agent_id="d-count"))
    count = await decay_engine.run_once()
    assert count == 3


async def test_decay_engine_old_memory_gets_lower_score(store, decay_engine):
    import datetime as dt

    m_fresh = await store.create(MemoryCreate(content="fresh", agent_id="d2"))
    m_old = await store.create(MemoryCreate(content="old", agent_id="d2"))

    old_date = (dt.datetime.now(dt.UTC) - dt.timedelta(days=30)).isoformat()
    await store._db.execute(
        "UPDATE memories SET last_accessed = ? WHERE id = ?", (old_date, m_old.id)
    )
    await store._db.commit()

    await decay_engine.run_once()

    fresh_updated = await store.get_by_id(m_fresh.id)
    old_updated = await store.get_by_id(m_old.id)

    assert fresh_updated is not None
    assert old_updated is not None
    assert fresh_updated.decay_score > old_updated.decay_score


async def test_decay_engine_start_stop(store, decay_engine):
    decay_engine.start()
    assert decay_engine._task is not None
    assert not decay_engine._task.done()
    decay_engine.stop()

    import asyncio

    await asyncio.sleep(0.05)
    assert decay_engine._task.done() or decay_engine._task.cancelled()
