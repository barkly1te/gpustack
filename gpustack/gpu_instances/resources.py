import asyncio
import re
from decimal import DecimalException
from typing import Literal, Optional, Tuple

from aiohttp import ClientError
from kubernetes.utils.quantity import parse_quantity
from kubernetes_asyncio.client.exceptions import ApiException
from pydantic import BaseModel, Field

from gpustack.api.exceptions import InvalidException
from gpustack.gpu_instances import worker_identity
from gpustack.gpu_instances.cluster_apis import ClusterOps
from gpustack.schemas.gpu_instance_types import GPUInstanceTypeSpec
from gpustack.schemas.gpu_instances import (
    KUBERES_RUN_ID_LABEL,
    GPUInstance,
    GPUInstanceResources,
)


def _positive(field: str, value: str, suffix: str = "") -> int:
    match = re.fullmatch(r"([1-9][0-9]{0,9})" + suffix, value)
    maximum = 2**33 - 1 if suffix else 2**31 - 1
    if match and (number := int(match[1])) <= maximum:
        return number
    quantity = "a positive integer in Gi" if suffix else "a positive integer"
    raise InvalidException(message=f"{field} needs {quantity}")


def validate_resources(
    resources: Optional[GPUInstanceResources], pool: GPUInstanceTypeSpec
) -> None:
    if resources is None:
        return
    count = resources.accelerator
    if not pool.acceleratable and count not in (None, "0"):
        raise InvalidException(message="This instance type has no accelerators")
    units = 1
    if pool.acceleratable and count is not None:
        units = _positive("accelerator", count)
    if (
        resources.accelerator_sliced_memory_percentage
        or resources.accelerator_sliced_cores_percentage
        or resources.accelerator_partitioned_profile
    ) and (not pool.acceleratable or units != 1):
        raise InvalidException(message="Slices and partitions require one card")
    for field, suffix in (("cpu", ""), ("ram", "Gi")):
        value = getattr(resources, field)
        if value is None:
            continue
        requested = _positive(field, value, suffix)
        if field == "cpu" and not pool.acceleratable:
            units = requested  # CPU-only pools allocate one RAM unit per CPU.
            continue
        unit = getattr(pool.unit_resources, field, None)
        if unit is None:
            continue
        try:
            bound = parse_quantity(unit) * units
        except (ValueError, DecimalException):
            bound = None
        if bound is None or not bound.is_finite() or bound <= 0:
            raise InvalidException(message=f"Invalid instance type {field} unit")
        if parse_quantity(value) > bound:
            raise InvalidException(
                message=f"spec.resources.{field} exceeds type limit ({units} x {unit})"
            )


_REJECTED = "Resource request rejected: "


def admission_rejection(error: Exception) -> Optional[str]:
    if not isinstance(error, ApiException) or error.status != 422:
        return None
    body = str(error.body or error.reason)
    if "spec.resources" not in body:
        return None
    if "no single eligible node" in body:
        return _REJECTED + "no single eligible node can fit the cards, CPU and RAM"
    return _REJECTED + "invalid resources or instance type capacity exceeded"


class ContainerResources(BaseModel):
    accelerator: str
    cpu: str
    ram: str


class ResourceReport(BaseModel):
    state: Literal[
        "waiting", "preparing", "observed", "rejected", "stopped", "unavailable"
    ]
    requests: Optional[ContainerResources] = None
    limits: Optional[ContainerResources] = None
    run_id: str = Field(alias="runId", default="")
    pod_uid: Optional[str] = Field(None, alias="podUid")
    reason: Optional[str] = None


# Only known exclusive device keys, never slice credits, partitions or RDMA.
_EXCLUSIVE = frozenset(
    "amd.com/gpu huawei.com/npu cambricon.com/mlu denglinai.com/gpu hygon.com/dcu "
    "iluvatar.com/gpu intel.com/gpu metax-tech.com/gpu mthreads.com/gpu "
    "nvidia.com/gpu alibabacloud.com/ppu".split()
)


async def read_workload(
    ops: ClusterOps, instance: GPUInstance
) -> Tuple[Optional[dict], Optional[dict]]:
    cr = await ops.read_instance(instance.name)
    if cr is None:
        return None, None
    meta = cr["metadata"]
    if (
        not meta.get("uid")
        or not worker_identity.matches(instance, cr)
        or meta.get("deletionTimestamp")
    ):
        raise ValueError("Unverified Instance")
    pod = await ops.read_instance_pod(instance.name)
    if pod is not None:
        metadata = pod["metadata"]
        if not metadata.get("uid") or not any(
            ref.get("controller") and ref.get("uid") == meta["uid"]
            for ref in metadata.get("ownerReferences", [])
        ):
            raise ValueError("Unverified Pod")
        (main,) = (c for c in pod["spec"]["containers"] if c["name"] == "main")
        spec = {**cr["spec"], "env": main.get("env")}
        if not worker_identity.matches(instance, {**cr, "spec": spec}):
            raise ValueError("Unverified main container")
        pod_run = (metadata.get("labels") or {}).get(KUBERES_RUN_ID_LABEL)
        if not worker_identity.retained(instance) and pod_run != instance.run_id:
            raise ValueError("Unverified Pod launch")
    return cr, pod


def pod_report(instance: GPUInstance, cr: dict, pod: Optional[dict]) -> ResourceReport:
    phase = (cr.get("status") or {}).get("phase")
    if cr["spec"].get("stop") or phase in ("Stopping", "Stopped", "Deleting"):
        return ResourceReport(state="unavailable")
    if not pod:
        return ResourceReport(
            state="waiting" if phase in ("Scheduling", "Pending") else "preparing"
        )
    status = pod["status"]
    phase = status["phase"]
    if phase not in ("Pending", "Running") or pod["metadata"].get("deletionTimestamp"):
        return ResourceReport(state="unavailable")
    if phase == "Running":
        states = {c["name"]: c["state"] for c in status.get("containerStatuses", [])}
        if (states.get("main") or {}).get("running") is None:
            return ResourceReport(state="unavailable")
    main = next(c for c in pod["spec"]["containers"] if c["name"] == "main")
    resources = main["resources"]
    (device,) = _EXCLUSIVE.intersection(resources["limits"]) or (None,)
    requests, limits = [
        ContainerResources(
            accelerator=v[device] if device else "0", cpu=v["cpu"], ram=v["memory"]
        )
        for v in (resources["requests"], resources["limits"])
    ]
    requested = instance.spec.resources
    mismatch = requested is not None and any(
        (value := getattr(requested, field)) is not None
        and parse_quantity(value) != parse_quantity(getattr(limits, field))
        for field in ("accelerator", "cpu", "ram")
    )
    state = "preparing" if pod["spec"].get("nodeName") else "waiting"
    if phase == "Running":
        state = "observed"
    reason = "Waiting for scheduling on one node" if state == "waiting" else None
    if mismatch:
        reason = "Pod limits differ from the request"
    return ResourceReport(
        state=state,
        requests=requests,
        limits=limits,
        podUid=pod["metadata"]["uid"],
        reason=reason,
    )


async def resource_report(ops: ClusterOps, instance: GPUInstance) -> ResourceReport:
    if instance.is_stopping() or instance.is_deleting() or instance.deleted_at:
        return ResourceReport(state="unavailable")
    if instance.is_stopped():
        reason = instance.status.phase_message or ""
        if reason.startswith(_REJECTED):
            return ResourceReport(state="rejected", reason=reason)
        return ResourceReport(state="stopped")
    try:
        cr, pod = await asyncio.wait_for(read_workload(ops, instance), timeout=10)
        if cr is None:
            return ResourceReport(
                state="preparing" if instance.is_creating() else "unavailable"
            )
        return pod_report(instance, cr, pod)
    except (ApiException, OSError, asyncio.TimeoutError, ClientError):
        return ResourceReport(state="unavailable", reason="Worker unavailable")
    except (ValueError, KeyError, TypeError, StopIteration, DecimalException):
        return ResourceReport(state="unavailable", reason="Cannot verify Pod resources")
