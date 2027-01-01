"""Record-only GPU instance reviews. No lifecycle actions or wall-clock jobs."""

from datetime import datetime, timedelta, timezone
from typing import Callable, Literal, Optional, Tuple
from uuid import uuid4

from pydantic import AwareDatetime, BaseModel, ConfigDict
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.gpu_instances.activity import (
    MAX_GAP,
    Access,
    Activity,
    Compute,
    OperatorMetrics,
    Run,
    current_run,
    merge_activity,
)
from gpustack.schemas.gpu_instances import GPUInstance, GPUInstanceIdleRecord

IDLE_PERIOD = timedelta(hours=4)
Workload = Literal["workspace", "service", "temporary"]


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Review(BaseModel):
    """A checkpoint, never an authorization to reclaim the instance."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    run: Run
    observer: str
    version: int
    activity_seq: int
    checked_at: AwareDatetime
    covered_until: Optional[AwareDatetime]
    last_active_at: Optional[AwareDatetime]
    expected_at: Optional[AwareDatetime]
    reason: str
    missing: Tuple[str, ...]

    def fresh(self, now: datetime) -> bool:
        return (
            self.covered_until is not None
            and self.covered_until <= self.checked_at <= now
            and now - self.covered_until <= MAX_GAP
        )


def _break_reason(previous, activity, observer):
    if previous is None or previous.expected_at is None:
        return "observing"
    if previous.observer != observer:
        return "restarted"
    if (
        not previous.fresh(activity.checked_at)
        or activity.covered_from > previous.covered_until
        or activity.covered_until <= previous.covered_until
    ):
        return "gap"
    return None


def review_idle(
    activity: Activity,
    previous: Optional[Review],
    *,
    observer: str,
    workload: Optional[Workload],
) -> Review:
    """Advance only on contiguous verified intervals from one collector lifetime."""
    if previous is not None and previous.run != activity.run:
        previous = None
    if previous and activity.checked_at < previous.checked_at:
        return previous.model_copy(
            update=dict(
                version=previous.version + 1,
                covered_until=None,
                expected_at=None,
                reason="unknown",
                missing=("clock.rollback",),
            )
        )
    last = previous.last_active_at if previous else None
    progress = activity.last_active_at
    newer = progress is not None and (last is None or progress > last)
    if newer:
        last = progress
    now = activity.checked_at
    expected = None
    if workload in ("temporary", "service"):
        reason = "excluded"
    elif workload != "workspace":
        reason = "unclassified"
    elif not activity.complete or not observer or (last and last > now):
        reason = "unknown"
    else:
        reset = _break_reason(previous, activity, observer)
        expected = now + IDLE_PERIOD if reset else previous.expected_at
        if progress is not None:
            expected = max(expected, progress + IDLE_PERIOD)
            reason = "active"
        elif reset:
            reason = reset
        elif activity.covered_until > expected:
            reason = "idle"
        else:
            reason = "observing"
    return Review(
        run=activity.run,
        observer=observer,
        version=previous.version + 1 if previous else 1,
        activity_seq=(previous.activity_seq if previous else 0) + int(newer),
        checked_at=now,
        covered_until=activity.covered_until,
        last_active_at=last,
        expected_at=expected,
        reason=reason,
        missing=activity.missing,
    )


def persistent_workspace(row: GPUInstance) -> bool:
    volume = row.spec.volume
    return bool(
        row.owner_principal_id == row.creator_id
        and row.cluster_id
        and row.persistent_volume_id
        and row.spec.volume_mount == "/workspace"
        and volume
        and volume.ephemeral is None
        and (volume.persistent or volume.persistent_template)
    )


async def get_record(
    session: AsyncSession, instance_id: int, *, lock: bool = False
) -> Optional[GPUInstanceIdleRecord]:
    """Writers must lock the parent first, including on first insert."""
    return await session.get(
        GPUInstanceIdleRecord, instance_id, with_for_update=lock, populate_existing=True
    )


class IdleRecorder:
    """One per trusted collector process. Each call joins the caller's transaction."""

    def __init__(self, clock: Callable[[], datetime] = utc_now):
        self.clock = clock
        self.observer = uuid4().hex

    async def record(
        self,
        session: AsyncSession,
        run: Run,
        *,
        workload: Optional[Workload] = None,
        compute: Optional[Compute | OperatorMetrics] = None,
        access: Optional[Access] = None,
    ) -> Optional[Review]:
        """Pass an independently verified current run, not a sample's identity.

        Call on collection failure too, leaving the unavailable inputs unset.
        Classification must come from server policy, never the instance name.
        A delayed writer for a replaced launch cannot update the current row.
        """
        row = await GPUInstance.one_by_id(
            session, run.instance_id, for_update=True, refresh=True
        )
        if not row:
            return None
        if not row.is_ready() and (
            row.run_id == run.run_id
            and row.environment_id == run.environment_id
            and row.cluster_id == run.cluster_id
            and row.owner_principal_id == run.owner_principal_id
            and row.creator_id == run.creator_id
        ):
            record = await get_record(session, row.id, lock=True)
            if record is not None:
                await session.delete(record)
                await session.flush()
            return None
        if current_run(row, run.pod_uid) != run:
            return None
        if not persistent_workspace(row):
            workload = "temporary"
        record = await get_record(session, row.id, lock=True)
        previous = Review.model_validate(record.payload) if record else None
        activity = merge_activity(run, self.clock(), compute, access)
        review = review_idle(
            activity, previous, observer=self.observer, workload=workload
        )
        if record is None:
            record = GPUInstanceIdleRecord(instance_id=row.id)
            session.add(record)
        record.payload = review.model_dump(mode="json")
        await session.flush()
        return review
