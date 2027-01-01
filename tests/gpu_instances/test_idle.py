from dataclasses import replace
from datetime import timedelta

import pytest
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.gpu_instances.activity import current_run, merge_activity
from gpustack.gpu_instances.idle import (
    IDLE_PERIOD,
    IdleRecorder,
    Review,
    get_record,
    review_idle,
)
from gpustack.schemas.gpu_instances import GPUInstance
from tests.fixtures.gpu_instance_activity import (
    MINUTE,
    NOW,
    idle_engine,
    instance,
    quiet,
)

RUN = current_run(instance(), "pod")


def tick(
    end, previous=None, *, run=RUN, observer="first", workload="workspace", **work
):
    compute, access = quiet(run, end)
    return review_idle(
        merge_activity(run, end, replace(compute, **work), access),
        previous,
        observer=observer,
        workload=workload,
    )


def test_offline_training_ends_with_checkpoint_and_requires_strict_recheck():
    review = None
    for minute in range(-360, 0):  # offline from 09:00, still running on one device
        review = tick(NOW + minute * MINUTE, review, gpu={"a": 0, "b": 1})
        assert review.reason == "active"
    review = tick(NOW, review, write_bytes=1)
    for minute in range(1, 241):  # keepalives only
        review = tick(NOW + minute * MINUTE, review)
        assert review.reason == "observing"
        assert (review.last_active_at, review.expected_at) == (NOW, NOW + IDLE_PERIOD)
    late = tick(NOW + IDLE_PERIOD + timedelta(seconds=1), review)
    assert late.reason == "idle"
    assert late.activity_seq == review.activity_seq
    assert late.version > review.version


def test_last_minute_activity_or_still_busy_invalidates_deadline():
    review = tick(NOW)
    for minute in range(1, 239):
        review = tick(NOW + minute * MINUTE, review)
    at = NOW + 239 * MINUTE
    active = tick(at, review, read_bytes=1)
    assert active.expected_at == at + IDLE_PERIOD
    assert tick(at + MINUTE, active).reason == "observing"
    assert tick(at + 2 * MINUTE, active, gpu={"a": 1, "b": 0}).reason == "active"


@pytest.mark.parametrize("workload", ["service", "temporary", None])
def test_only_known_personal_workspaces_can_be_reviewed(workload):
    review = tick(NOW, workload=workload)
    assert review.expected_at is None
    assert tick(NOW + MINUTE, review).expected_at == NOW + MINUTE + IDLE_PERIOD


def test_partial_activity_protects_but_recovery_and_new_observers_start_over():
    before = tick(NOW, cpu=1)
    outage = tick(NOW + MINUTE, before, cpu=1, read_bytes=None)
    assert outage.last_active_at == NOW + MINUTE
    assert outage.reason == "unknown" and outage.expected_at is None
    restored = tick(NOW + MINUTE * 2, outage)
    assert restored.expected_at == NOW + MINUTE * 2 + IDLE_PERIOD
    restarted = tick(NOW + MINUTE * 3, restored, observer="second")
    assert restarted.reason == "restarted"
    assert restarted.expected_at == NOW + MINUTE * 3 + IDLE_PERIOD
    assert not restarted.fresh(NOW + MINUTE * 6)


def test_gap_even_with_fresh_samples_and_replaced_pod_do_not_bridge_windows():
    previous = tick(NOW, cpu=1)
    for delay in [MINUTE * 2, IDLE_PERIOD * 2]:
        review = tick(NOW + delay, previous)
        assert review.reason == "gap"
        assert review.expected_at == NOW + delay + IDLE_PERIOD
    replacement = RUN.model_copy(update={"pod_uid": "replacement"})
    review = tick(NOW + MINUTE, previous, run=replacement)
    assert review.last_active_at is None and review.activity_seq == 0
    assert review.expected_at == NOW + MINUTE + IDLE_PERIOD


def test_rollback_cannot_open_an_earlier_idle_window():
    checked = tick(NOW)
    for minutes in (3, 2, 1):
        checked = tick(NOW - minutes * MINUTE, checked)
        assert (checked.expected_at, checked.checked_at) == (None, NOW)
    recovered = tick(NOW + MINUTE, checked)
    assert recovered.expected_at == NOW + MINUTE + IDLE_PERIOD


@pytest.mark.asyncio
async def test_recording_is_private_durable_and_refuses_wrong_launch():
    engine = await idle_engine()
    now = NOW
    recorder = IdleRecorder(lambda: now)

    async def record(session, run=RUN):
        compute, access = quiet(run, now)
        return await recorder.record(
            session, run, compute=compute, access=access, workload="workspace"
        )

    try:
        async with AsyncSession(engine) as session:
            first = await record(session)
            assert first.expected_at == NOW + IDLE_PERIOD
            await session.commit()
        async with AsyncSession(engine) as session:
            for field, wrong in [("creator_id", 12), ("run_id", "f" * 32)]:
                assert not await record(session, RUN.model_copy(update={field: wrong}))
            saved = await get_record(session, 1)
            assert Review.model_validate(saved.payload) == first
            row = await GPUInstance.one_by_id(session, 1)
            assert row.is_ready() and "payload" not in row.model_dump()
            now += MINUTE
            second = await record(session)
            assert second.expected_at == first.expected_at
            now += MINUTE
            unknown = await recorder.record(session, RUN, workload="workspace")
            assert unknown.expected_at is None
            assert unknown.missing == ("access.missing", "compute.missing")
            row.persistent_volume_id = None
            await session.flush()
            excluded = await record(session, current_run(row, "pod"))
            assert excluded.reason == "excluded" and excluded.expected_at is None
    finally:
        await engine.dispose()


@pytest.mark.parametrize("change", ["cluster", "volume", "readiness", "shared"])
@pytest.mark.asyncio
async def test_idle_window_does_not_survive_a_workspace_change(change):
    engine = await idle_engine(owner_principal_id=12 if change == "shared" else 11)
    now = NOW
    recorder = IdleRecorder(lambda: now)

    async def record(session, run):
        compute, access = quiet(run, now)
        return await recorder.record(
            session, run, compute=compute, access=access, workload="workspace"
        )

    try:
        async with AsyncSession(engine) as session:
            row = await GPUInstance.one_by_id(session, 1)
            first = await record(session, current_run(row, "pod"))
            if change == "shared":
                assert first.expected_at is None
                return
            assert first.expected_at == NOW + IDLE_PERIOD
            now += MINUTE
            if change == "readiness":
                row.status = row.status.model_copy(update={"phase": "Stopped"})
                await session.flush()
                assert await record(session, RUN) is None
                row.status = row.status.model_copy(update={"phase": "Ready"})
            else:
                field = "cluster_id" if change == "cluster" else "persistent_volume_id"
                setattr(row, field, getattr(row, field) + 1)
            await session.flush()
            review = await record(session, current_run(row, "pod"))
            assert review.expected_at == now + IDLE_PERIOD
    finally:
        await engine.dispose()
