from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
import pytest_asyncio
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api import exceptions as errors
from gpustack.api.tenant import TenantContext
from gpustack.gpu_instances.resources import resource_report, validate_resources
from gpustack.routes import gpu_instances as routes
from gpustack.schemas.clusters import GpuInstanceOptions, K8sOptions
from gpustack.schemas.gpu_instance_types import GPUInstanceType, GPUInstanceTypeSpec
from gpustack.schemas import gpu_instances as gi
from gpustack.schemas.principals import PrincipalType

POOL = GPUInstanceTypeSpec(
    acceleratable=True, unitResources={"cpu": "12000m", "ram": "48Gi"}
)
DESIRED = {"accelerator": "2", "cpu": "16", "ram": "64Gi"}


def personal(uid):
    return TenantContext(
        user=SimpleNamespace(id=uid, kind=PrincipalType.USER),
        current_principal_id=uid,
        current_is_personal_scope=True,
        is_platform_admin=False,
        org_role=None,
        accessible_cluster_ids={2},
    )


@pytest_asyncio.fixture
async def session(monkeypatch):
    options = K8sOptions(gpu_instance_options=GpuInstanceOptions())
    cluster = routes.Cluster(
        id=2, name="pool", owner_principal_id=9, k8s_options=options
    )
    monkeypatch.setattr(routes.Cluster, "one_by_id", AsyncMock(return_value=cluster))
    owner = AsyncMock(return_value=personal(1).user)
    monkeypatch.setattr(routes.Principal, "one_by_id", owner)
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(gi.GPUInstance.__table__.create)
        await conn.run_sync(GPUInstanceType.__table__.create)
    async with AsyncSession(engine, expire_on_commit=False) as s:
        pool = GPUInstanceType(
            cluster_id=2, name="pool", spec=POOL, snapshot="sha1:pool"
        )
        s.add(pool)
        await s.commit()
        yield s
    await engine.dispose()


def create_input(**overrides):
    spec = dict(
        type="pool",
        image="busybox",
        volume={"ephemeral": {}},
        resources=DESIRED | overrides,
    )
    return gi.GPUInstanceCreate(name="work", cluster_id=2, spec=spec)


@pytest.mark.parametrize(
    "field,values",
    [
        ("accelerator", ("", "0", "1.5", "-1", "9999999999")),
        ("acceleratorSlicedMemoryPercentage", (100,)),
        ("acceleratorPartitionedProfile", ("profile",)),
        ("cpu", ("25", "500m")),
        ("ram", ("0Gi", "64G", "97Gi", "1.5Gi")),
    ],
)
def test_validate_resources(field, values):
    for value in values:
        with pytest.raises(errors.InvalidException):
            validate_resources(create_input(**{field: value}).spec.resources, POOL)


def test_independent_defaults():
    for key in ("cpu", "ram"):
        validate_resources(create_input(**{key: None}).spec.resources, POOL)
    legacy = GPUInstanceTypeSpec(acceleratable=True)
    validate_resources(create_input().spec.resources, legacy)
    cpu = GPUInstanceTypeSpec(unitResources={"ram": "4Gi"})
    validate_resources(create_input(accelerator=None).spec.resources, cpu)
    with pytest.raises(errors.InvalidException):
        validate_resources(
            create_input(accelerator=None, ram="65Gi").spec.resources, cpu
        )


@pytest.mark.asyncio
async def test_entitlements_on_create_and_edit(session):
    with pytest.raises(errors.InvalidException) as exc:
        await routes.create_gpu_instance(session, personal(1), create_input(ram="97Gi"))
    assert "ram" in exc.value.message
    saved = await routes.create_gpu_instance(session, personal(1), create_input())
    row = await session.get(gi.GPUInstance, saved.id)
    assert row.convert_to_kuberes()["spec"]["resources"] == DESIRED
    row.status = gi.GPUInstanceStatus(phase="Stopped")
    await session.commit()
    edit = gi.GPUInstanceUpdate(spec=create_input(cpu="25").spec)
    with pytest.raises(errors.ForbiddenException):
        await routes.update_gpu_instance(session, personal(2), saved.id, edit)
    with pytest.raises(errors.InvalidException) as exc:
        await routes.update_gpu_instance(session, personal(1), saved.id, edit)
    assert "cpu" in exc.value.message


def workload(row):
    cr = row.convert_to_kuberes()
    cr["metadata"]["uid"] = "instance"
    cr["status"] = {"phase": "Pending"}
    limits = {"cpu": "16", "memory": "64Gi", "nvidia.com/gpu": "2"}
    spec = dict(limits=limits, requests=limits.copy())
    main = dict(name="main", resources=spec, env=cr["spec"].get("env", []))
    meta = dict(uid="pod", labels=cr["metadata"]["labels"].copy())
    meta["ownerReferences"] = [dict(controller=True, uid="instance")]
    container = dict(name="main", state={"running": {}})
    status = dict(phase="Pending", containerStatuses=[container])
    pod = dict(metadata=meta, spec={"containers": [main]}, status=status)
    ops = AsyncMock()
    ops.read_instance.return_value = cr
    ops.read_instance_pod.return_value = pod
    ops.__aenter__.return_value = ops
    return ops, pod, main


@pytest.mark.asyncio
@pytest.mark.parametrize("overcommit", [True, False])
async def test_readback(session, monkeypatch, overcommit):
    created = await routes.create_gpu_instance(session, personal(1), create_input())
    row = await session.get(gi.GPUInstance, created.id)
    ops, pod, main = workload(row)
    factory = Mock(return_value=ops)
    monkeypatch.setattr(routes, "ClusterOps", factory)
    if overcommit:
        main["resources"]["requests"].update(cpu="1600m", memory="8Gi")
    with pytest.raises(errors.NotFoundException):
        await routes.get_instance_resources(Mock(), session, personal(2), row.id)
    factory.assert_not_called()
    report = await routes.get_instance_resources(Mock(), session, personal(1), row.id)
    assert factory.call_args.kwargs["cluster_owner_principal_identifier"] == "user-1"
    assert report.run_id == row.run_id and report.pod_uid == "pod"
    assert report.state == "waiting" and report.limits.model_dump() == DESIRED
    expected = {"cpu": "1600m", "ram": "8Gi"} if overcommit else {}
    assert report.requests.model_dump() == {**DESIRED, **expected}
    pod["spec"]["nodeName"] = "worker"
    assert (await resource_report(ops, row)).state == "preparing"
    pod["status"]["phase"] = "Running"
    assert (await resource_report(ops, row)).state == "observed"
    stale_pod_status = [{"name": "sshd", "state": {"running": {}}}]
    for source, key, bad in (
        (main, "env", [{"name": "GPUSTACK_RUN_ID", "value": "stale"}]),
        (pod["metadata"], "labels", {}),
        (pod["metadata"], "ownerReferences", []),
        (pod["status"], "phase", "Failed"),
        (pod["status"], "phase", "Succeeded"),
        (pod["status"], "containerStatuses", stale_pod_status),
        (ops.read_instance.return_value["status"], "phase", "Stopping"),
    ):
        prior = source[key]
        source[key] = bad
        report = await resource_report(ops, row)
        assert report.state == "unavailable" and report.limits is None
        source[key] = prior
    row.status = gi.GPUInstanceStatus(phase="Deleting")
    assert (await resource_report(ops, row)).state == "unavailable"
