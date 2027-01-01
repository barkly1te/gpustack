"""Run-scoped evidence for GPU instances, not an idle or lifecycle policy.

These are internal inputs from trusted collectors, not a client or SSH wire
format. A window certifies coverage of (start, end], not just a heartbeat.
Never synthesize a window by subtracting a polling period from a point sample.
"""

import json
from dataclasses import dataclass
from datetime import datetime, timedelta
from math import isfinite
from typing import Annotated, Mapping, Optional, Tuple

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, ValidationError
from pydantic import field_validator

from gpustack.schemas.gpu_instances import GPUInstance

MAX_GAP = timedelta(minutes=2)
Identity = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]


class Run(BaseModel):
    """Server identity plus an independently verified current Pod and allocation."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    owner_principal_id: PositiveInt
    creator_id: PositiveInt
    instance_id: PositiveInt
    cluster_id: Optional[PositiveInt] = None
    persistent_volume_id: Optional[PositiveInt] = None
    environment_id: Identity
    run_id: Identity
    pod_uid: str = Field(pattern=r"^\S+$")
    node_name: str = Field(pattern=r"^\S+$")
    devices: Tuple[str, ...] = Field(min_length=1)
    unsupported_access: bool

    @field_validator("devices")
    @classmethod
    def physical_devices(cls, ids: Tuple[str, ...]) -> Tuple[str, ...]:
        if len(ids) != len(set(ids)) or any(not i or i.strip() != i for i in ids):
            raise ValueError("Expected distinct physical device IDs")
        return tuple(sorted(ids))


def current_run(row: GPUInstance, pod_uid: str) -> Optional[Run]:
    """Bind a verified Pod UID to the server row; never infer from name or IP."""
    if not row.is_ready() or row.deleted_at is not None:
        return None
    resources = row.spec.resources
    if not resources or (
        resources.accelerator_partitioned_profile
        or resources.accelerator_sliced_cores_percentage
        or resources.accelerator_sliced_memory_percentage
    ):
        return None
    groups = row.status.allocations or ()
    if not groups or any(not g.accelerators for g in groups):
        return None
    cards = [card for group in groups for card in group.accelerators]
    if any(card.mode != 1 for card in cards):  # exclusive only
        return None
    ids = tuple(card.id for card in cards)
    if str(len(ids)) != resources.accelerator:
        return None
    ports = (row.spec.ports or []) + (row.status.ports or [])
    try:
        return Run(
            owner_principal_id=row.owner_principal_id,
            creator_id=row.creator_id,
            instance_id=row.id,
            cluster_id=row.cluster_id,
            persistent_volume_id=row.persistent_volume_id,
            environment_id=getattr(row, "environment_id", None),
            run_id=getattr(row, "run_id", None),
            pod_uid=pod_uid,
            node_name=row.status.node_name,
            devices=ids,
            unsupported_access=any(
                p.port != 22
                or p.protocol != "TCP"
                or (p.name or "SSH").upper() != "SSH"
                or p.access_params
                for p in ports
            ),
        )
    except ValidationError:
        return None


@dataclass(frozen=True)
class OperatorMetrics:
    """Instance/metrics metadata; verify CR UID, Pod and run independently."""

    run: Run
    instance_uid: str
    metadata: Mapping
    attributed: bool = False  # main alone does not exclude cache warming


@dataclass(frozen=True)
class Window:
    run: Run
    start: datetime
    end: datetime


@dataclass(frozen=True)
class Compute(Window):
    """Per-device work and workload deltas; never memory residency or raw totals."""

    gpu: Optional[Mapping[str, Optional[float]]] = None
    cpu: Optional[float] = None
    read_bytes: Optional[int] = None
    write_bytes: Optional[int] = None
    attributed: Optional[bool] = None  # probes and cache warming filtered out
    blocked: Optional[bool] = None


@dataclass(frozen=True)
class Access(Window):
    """Positive coverage requires all access paths, even with no open session.

    Only real input or transfer progress belongs here. Polls, open sockets and
    keepalives carry no activity time. No commands, file names or payloads.
    """

    covered: bool = False
    last_input_at: Optional[datetime] = None
    last_transfer_at: Optional[datetime] = None


@dataclass(frozen=True)
class Activity:
    run: Run
    checked_at: datetime
    covered_from: Optional[datetime]
    covered_until: Optional[datetime]
    last_active_at: Optional[datetime]
    missing: Tuple[str, ...]

    @property
    def complete(self) -> bool:
        return not self.missing

    @property
    def state(self) -> str:
        if self.last_active_at is not None:
            return "active"
        return "quiet" if self.complete else "unknown"


def _aware(value):
    return isinstance(value, datetime) and value.utcoffset() is not None


def _invalid(window, run, now):
    if window is None:
        return "missing"
    if window.run != run:
        return "identity"
    start, end = window.start, window.end
    if not (_aware(start) and _aware(end) and start < end <= now):
        return "timestamp"
    if max(now - end, end - start) > MAX_GAP:
        return "gap"
    return None


def _fresh_time(value, now):
    try:
        at = datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    if _aware(at) and at <= now and now - at <= MAX_GAP:
        return at


def _operator(sample, run, now, missing, active):
    # GPU point readings cannot certify a window. PSI measures waiting, not bytes.
    missing.extend(("gpu.coverage", "read", "write", "blocked"))
    try:
        meta = sample.metadata
        data = json.loads(meta["annotations"]["worker.gpustack.ai/activity-v1"])
        if (
            sample.run != run
            or not sample.instance_uid
            or meta["uid"] != sample.instance_uid
            or data["podUID"] != run.pod_uid
            or data["nodeName"] != run.node_name
            or data["expectedCards"] != len(run.devices)
        ):
            missing.append("compute.identity")
            return
        if sample.attributed is not True:
            missing.append("attribution")
            return
        for card in data.get("cards", []):
            at = _fresh_time(card.get("processAt"), now)
            value = card.get("mainCoresPercent")
            if (
                card.get("state") == "measured"
                and card.get("id") in run.devices
                and at
                and _fresh_time(card.get("cardAt"), now)
                and type(value) is int
                and 0 < value <= 100
            ):
                active.append(at)
        cpu = data["cpuCoreNanoSeconds"]
        start = _fresh_time(cpu.get("from"), now)
        end = _fresh_time(cpu.get("at"), now)
        delta = cpu.get("delta")
        if (
            cpu.get("state") != "measured"
            or not start
            or not end
            or start >= end
            or type(delta) is not int
            or delta < 0
        ):
            missing.append("cpu")
        elif delta:
            active.append(end)
    except (KeyError, TypeError, ValueError, AttributeError, RecursionError):
        missing.append("compute.invalid")


def _compute(window, missing, active):
    if window.attributed is not True:
        missing.append("attribution")
        return
    if window.blocked is not False:
        missing.append("blocked")
    gpu = window.gpu if isinstance(window.gpu, Mapping) else {}
    if set(gpu) != set(window.run.devices):
        missing.append("devices")
    for source, value in (
        *(("gpu", gpu.get(key)) for key in window.run.devices),
        ("cpu", window.cpu),
        ("read", window.read_bytes),
        ("write", window.write_bytes),
    ):
        if (
            type(value) not in (float, int)
            or (isinstance(value, float) and not isfinite(value))
            or value < 0
            or (source == "gpu" and value > 100)
        ):
            missing.append(source)
        elif value > 0:
            active.append(window.end)


def _access(window, missing, active):
    if window.covered is not True or window.run.unsupported_access:
        missing.append("access.coverage")
    for at in (window.last_input_at, window.last_transfer_at):
        if at is None:
            continue
        if _aware(at) and window.start < at <= window.end:
            active.append(at)
        else:
            missing.append("access.event_time")


def merge_activity(
    run: Run,
    now: datetime,
    compute: Optional[Compute | OperatorMetrics] = None,
    access: Optional[Access] = None,
) -> Activity:
    """Intersect coverage, but keep positive evidence even across partial outages."""
    if not _aware(now):
        raise ValueError("An aware server clock is required")
    missing, active = [], []
    for source, window, collect in (
        ("compute", compute, _compute),
        ("access", access, _access),
    ):
        if isinstance(window, OperatorMetrics):
            _operator(window, run, now, missing, active)
            continue
        problem = _invalid(window, run, now)
        if problem:
            missing.append(f"{source}.{problem}")
        else:
            collect(window, missing, active)
    start = end = None
    if not missing:
        start = max(compute.start, access.start)
        end = min(compute.end, access.end)
        if start >= end:
            missing.append("nonoverlap")
            start = end = None
    return Activity(
        run, now, start, end, max(active, default=None), tuple(sorted(set(missing)))
    )
