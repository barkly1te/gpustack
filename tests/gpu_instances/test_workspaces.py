"""Local SQL fixture with a worker boundary that can lose its create response."""

import json
from copy import deepcopy
from time import time
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import pytest_asyncio
from fastapi import Response
from sqlalchemy import update
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import (
    ConflictException,
    ForbiddenException,
    InvalidException,
    NotFoundException,
)
from gpustack.api.tenant import TenantContext
from gpustack.gpu_instances import system_disk, workspaces as ws
from gpustack.routes import gpu_instances as routes
from gpustack.routes.personal_work_volumes import readiness
from gpustack.schemas.gpu_instance_persistent_volumes import (
    GPUInstancePersistentVolumeCreate,
    GPUInstancePersistentVolumePublic,
    GPUInstancePersistentVolumeUpdate,
)
from gpustack.schemas.gpu_instance_types import GPUInstanceType, GPUInstanceTypeSpec
from gpustack.schemas.gpu_instances import (
    GPUInstanceCreate,
    GPUInstanceUpdate,
    GPUInstanceStatus,
)
from gpustack.schemas.gpu_instances import GPUInstance
from gpustack.schemas.principals import Principal, PrincipalType


def publish(path, text):
    path.touch(mode=0o640)
    path.write_text(text)


@pytest_asyncio.fixture
async def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSTACK_PERSONAL_WORK_CLUSTER_ID", "7")
    monkeypatch.setenv("GPUSTACK_PERSONAL_WORK_TYPE_ID", "4")
    monkeypatch.setenv("GPUSTACK_PERSONAL_WORK_EVIDENCE_DIR", str(tmp_path))
    monkeypatch.setattr(ws, "personal_cluster_ids", AsyncMock(return_value={7}))
    ops = AsyncMock()
    ops.__aenter__.return_value = ops
    monkeypatch.setattr(ws, "client", lambda *args: ops)
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        for model in (
            Principal,
            ws.Cluster,
            ws.Storage,
            ws.Volume,
            ws.Binding,
            GPUInstance,
            GPUInstanceType,
        ):
            await conn.run_sync(model.__table__.create)
    async with AsyncSession(engine, expire_on_commit=False) as session:
        session.add_all(
            [
                Principal(id=i, name=f"student-{i}", kind=PrincipalType.USER)
                for i in [1, 2]
            ]
        )
        session.add(
            ws.Cluster(
                id=7,
                owner_principal_id=3,
                name="test",
                k8s_options={"gpuInstanceOptions": {}},
            )
        )
        storage = ws.Storage(
            id=4,
            name="nfs",
            owner_principal_id=3,
            spec={"nfs": {"server": "storage", "share": "/personal"}},
        )
        session.add(storage)
        await session.commit()
        await session.refresh(storage)
        actual = {
            "metadata": {"name": "gpustack.user-1.nfs"},
            "spec": ws.spec_persistent_volume_type(storage, "user-1"),
        }
        ops.create_persistent_volume_type.return_value = actual
        ops.read_persistent_volume_type.return_value = actual
        ops.read_persistent_volume.return_value = dict(
            metadata=dict(
                uid="claim-1", name="kb310-c7-u1", namespace="gpustack-user-1"
            ),
            spec=dict(type="gpustack.user-1.nfs", accessMode="ReadWriteMany"),
            status=dict(phase="Available"),
        )
        yield session, ws.configured(), ops
    await engine.dispose()


@pytest.mark.asyncio
async def test_allocation_retries_same_volume_after_lost_response(workspace):
    s, policy, ops = workspace
    await ws.reserve_on_signup(s, await s.get(Principal, 1))
    await s.commit()
    ops.create_persistent_volume.side_effect = [TimeoutError, {}]
    with pytest.raises(TimeoutError):
        await ws.provision(s, 1, policy, 80)
    before = (await s.exec(select(ws.Volume))).one()
    assert before.status.phase == "Pending"
    s.expunge_all()
    for _ in range(2):
        await ws.provision(s, 1, policy, 80)
    after = (await s.exec(select(ws.Volume))).one()
    assert (
        before.id == after.id == (await s.get(ws.Binding, (1, 7))).persistent_volume_id
    )
    assert after.status.phase == "Ready"
    assert ops.create_persistent_volume.await_count == 2
    assert (
        ops.create_persistent_volume.await_args.kwargs["spec"]["accessMode"]
        == "ReadWriteMany"
    )


@pytest.mark.asyncio
async def test_retry_does_not_create_storage_for_a_changed_type(workspace):
    s, policy, ops = workspace
    ops.create_persistent_volume_type.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        await ws.provision(s, 1, policy, 80)
    storage = await s.get(ws.Storage, policy.type_id)
    storage.name = "new-type"
    await s.commit()
    await ws.provision(s, 1, policy, 80)
    assert ops.create_persistent_volume_type.await_count == 1
    ops.create_persistent_volume.assert_not_called()
    assert (await s.exec(select(ws.Volume))).one().status.phase == "Pending"


@pytest.mark.asyncio
@pytest.mark.parametrize("enable_request", [False, True])
async def test_explicit_legacy_choice_checks_owner_and_worker_uid(
    workspace, monkeypatch, enable_request
):
    s, policy, ops = workspace
    if enable_request:
        policy = enable_requests(policy, monkeypatch)
    for vid, owner in [(10, 1), (11, 1), (20, 2)]:
        s.add(
            ws.Volume(
                id=vid,
                owner_principal_id=owner,
                name=f"old-{vid}",
                persistent_volume_type_id=4,
                spec=ws.Spec(type_="nfs"),
            )
        )
    await s.commit()
    ops.read_persistent_volume.return_value["metadata"]["name"] = "old-11"
    path = policy.directory / "choice-7-1.json"
    await ws.provision(s, 1, policy, 80)
    assert not await s.get(ws.Binding, (1, 7))
    for vid, uid in [(20, "claim-1"), (11, "old"), (11, "claim-1")]:
        publish(
            path,
            json.dumps(
                dict(
                    cluster_id=7,
                    owner_principal_id=1,
                    volume_id=vid,
                    volume_name=f"old-{vid}",
                    volume_type_id=4,
                    pvc_uid=uid,
                )
            ),
        )
        await ws.provision(s, 1, policy, 80)
        slot = await s.get(ws.Binding, (1, 7))
        if vid != 11 or uid != "claim-1":
            assert not slot
    assert slot.persistent_volume_id == 11
    if enable_request:
        assert not list(policy.request_dir.iterdir())
    assert len((await s.exec(select(ws.Volume))).all()) == 3
    ops.create_persistent_volume.assert_not_called()


@pytest.mark.asyncio
async def test_legacy_volume_starts_deleting_during_claim_check(workspace, monkeypatch):
    s, policy, _ = workspace
    s.add(
        ws.Volume(
            id=11,
            owner_principal_id=1,
            name="old-11",
            persistent_volume_type_id=4,
            spec=ws.Spec(type_="nfs"),
        )
    )
    await s.commit()
    publish(
        policy.directory / "choice-7-1.json",
        json.dumps(
            dict(
                cluster_id=7,
                owner_principal_id=1,
                volume_id=11,
                volume_name="old-11",
                volume_type_id=4,
                pvc_uid="claim-1",
            )
        ),
    )

    async def retiring(ops, pv, storage, create):
        await s.execute(
            update(ws.Volume)
            .where(ws.Volume.id == pv.id)
            .values(status={"phase": "Deleting"})
            .execution_options(synchronize_session=False)
        )
        return {"metadata": {"uid": "claim-1"}}

    probe = AsyncMock(side_effect=retiring)
    monkeypatch.setattr(ws, "inspect_claim", probe)
    await ws.provision(s, 1, policy, 80)
    probe.assert_awaited_once()
    assert not await s.get(ws.Binding, (1, 7))


@pytest.mark.asyncio
async def test_inactive_or_ungranted_account_is_skipped(workspace):
    s, policy, ops = workspace
    student = await s.get(Principal, 1)
    student.is_active = False
    await s.commit()
    await ws.provision(s, 1, policy, 80)
    ws.personal_cluster_ids.return_value = set()
    await ws.provision(s, 2, policy, 80)
    assert not (await s.exec(select(ws.Binding))).all()
    ops.create_persistent_volume.assert_not_called()


async def personal(session, owner=1):
    return TenantContext(
        await session.get(Principal, owner),
        False,
        owner,
        None,
        {7},
        current_is_personal_scope=True,
    )


@pytest_asyncio.fixture
async def prepared(workspace):
    s, policy, ops = workspace
    s.add(
        GPUInstanceType(
            cluster_id=7, name="gpu", spec=GPUInstanceTypeSpec(), snapshot="test"
        )
    )
    await s.commit()
    await ws.provision(s, 1, policy, 80)
    pv = (await s.exec(select(ws.Volume))).one()
    proof = dict(
        cluster_id=7,
        owner_principal_id=1,
        volume_id=pv.id,
        volume_name=pv.name,
        volume_type_id=4,
        limit_bytes=policy.limit,
        shared_write=True,
        pvc_uid="claim-1",
        verified_at=int(time()),
    )
    path = policy.directory / f"7-1-{pv.id}.json"
    publish(path, json.dumps(proof))
    return s, ops, path, proof


def request(name="first", **kwargs):
    return GPUInstanceCreate(
        name=name, cluster_id=7, spec=dict(type_="gpu", image="example", **kwargs)
    )


@pytest.mark.asyncio
async def test_readiness_and_cross_account_rules(prepared, monkeypatch):
    s, ops, path, proof = prepared
    ctx = await personal(s)
    response = Response()
    state = await readiness(s, ctx, 7, response)
    assert state.ready, state
    assert state.limit_bytes == 300000000000 and state.quota_status == "verified"
    assert state.mount_path == "/workspace" and state.reason is None
    assert state.binding.model_dump() == dict(
        cluster_id=7, state="bound", volume_id=proof["volume_id"], error_code=None
    )
    assert response.headers["Cache-Control"] == "private, no-store"
    other = await personal(s, 2)
    missing = await readiness(s, other, 7, Response())
    assert not missing.ready and missing.binding is None
    with pytest.raises(NotFoundException):
        await readiness(s, other, 8, Response())
    other.current_is_personal_scope = False
    with pytest.raises(ForbiddenException):
        await readiness(s, other, 7, Response())
    monkeypatch.setenv("GPUSTACK_PERSONAL_WORK_CLUSTER_ID", "8")
    legacy = await readiness(s, ctx, 7, Response())
    assert not legacy.enabled and legacy.reason == "not_configured"
    assert legacy.mount_path is None and legacy.binding is None


@pytest.mark.asyncio
async def test_two_instances_and_start_revalidate_live_claim(prepared):
    s, ops, path, proof = prepared
    ctx = await personal(s)
    for name in ["first", "second"]:
        instance = await routes.create_gpu_instance(s, ctx, request(name))
        assert instance.spec.volume.persistent.name == proof["volume_name"]
    row = await s.get(GPUInstance, instance.id)
    row.status = GPUInstanceStatus(phase="Stopped")
    await s.commit()
    edit = GPUInstanceUpdate(spec=request(volumeMount="/other").spec)
    with pytest.raises(InvalidException):
        await routes.update_gpu_instance(s, ctx, row.id, edit)
    claim = ops.read_persistent_volume.return_value
    claim["metadata"]["uid"] = "replacement"
    with pytest.raises(ConflictException):
        await routes.start_gpu_instance(s, ctx, row.id)
    assert row.is_stopped()
    claim["metadata"]["uid"] = "claim-1"
    assert (await routes.start_gpu_instance(s, ctx, row.id)).status.phase == "Starting"


@pytest.mark.parametrize(
    "override",
    [
        {"volumeMount": "/tmp"},
        {"volume": {"persistent": {"name": "other"}}},
        {"volume": {"ephemeral": {}}},
        {"volume": {"persistentTemplate": {"name": "new", "spec": {"type": "nfs"}}}},
    ],
)
@pytest.mark.asyncio
async def test_managed_create_rejects_volume_overrides(prepared, override):
    s, _, _, _ = prepared
    with pytest.raises(InvalidException):
        await routes.create_gpu_instance(s, await personal(s), request(**override))
    assert not (await s.exec(select(GPUInstance))).all()


@pytest.mark.asyncio
async def test_no_fallback_on_stale_or_missing_evidence(prepared):
    s, ops, path, proof = prepared
    ctx = await personal(s)
    for changes in [
        dict(limit_bytes=1024),
        dict(verified_at=1),
        dict(owner_principal_id=2),
        dict(volume_id=99),
        dict(verified_at=int(time()) + 100),
        dict(shared_write=False),
    ]:
        publish(path, json.dumps({**proof, **changes}))
        with pytest.raises(ConflictException):
            await routes.create_gpu_instance(s, ctx, request())
    path.unlink()
    assert (await readiness(s, ctx, 7, Response())).reason == "quota_unknown"
    publish(path, json.dumps(proof))
    ops.read_persistent_volume.return_value["spec"]["accessMode"] = "ReadWriteOnce"
    assert (await readiness(s, ctx, 7, Response())).reason == "shared_write_unavailable"
    ops.read_persistent_volume.side_effect = TimeoutError
    assert (await readiness(s, ctx, 7, Response())).reason == "storage_unavailable"
    assert not (await s.exec(select(GPUInstance))).all()


@pytest.mark.asyncio
async def test_direct_requests_cannot_allocate_or_reclaim_personal_storage(prepared):
    from gpustack.routes import gpu_instance_persistent_volumes as volumes
    from gpustack.gpu_instances.workspace_retention import (
        check_user_removal,
        check_cluster_removal,
    )

    s, ops, path, proof = prepared
    ctx = await personal(s)
    ctx.accessible_cluster_owner_ids = {3}
    obj = volumes.GPUInstancePersistentVolumeCreate(name="extra", spec={"type": "nfs"})
    with pytest.raises(ConflictException):
        await volumes.create_gpu_instance_persistent_volume(s, ctx, obj)
    with pytest.raises(ConflictException):
        await volumes.delete_gpu_instance_persistent_volume(s, ctx, proof["volume_id"])
    with pytest.raises(ForbiddenException):
        await volumes.delete_gpu_instance_persistent_volume(
            s, await personal(s, 2), proof["volume_id"]
        )
    with pytest.raises(ConflictException):
        await check_user_removal(s, 1)
    with pytest.raises(ConflictException):
        await check_cluster_removal(s, 7)
    await check_user_removal(s, 2)
    assert (await s.exec(select(ws.Volume))).one().status.phase == "Ready"


@pytest.mark.asyncio
async def test_legacy_release_is_blocked_even_when_controller_receives_delete(prepared):
    from gpustack.gpu_instances.controllers import (
        GPUInstanceController,
        GPUInstancePersistentVolumeController,
    )
    from gpustack.config.config import get_global_config

    s, ops, path, proof = prepared
    ctx = await personal(s)
    pv = await s.get(ws.Volume, proof["volume_id"])
    legacy = request(
        volume={
            "persistentTemplate": {
                "name": pv.name,
                "spec": pv.spec,
                "releaseWithInstance": True,
            }
        }
    )
    row = GPUInstance(
        name="old",
        spec=legacy.spec,
        status=GPUInstanceStatus(phase="Stopped"),
        owner_principal_id=1,
        cluster_id=7,
        persistent_volume_id=pv.id,
    )
    s.add(row)
    await s.commit()
    with pytest.raises(ConflictException):
        await routes.delete_gpu_instance(s, ctx, row.id, if_match=[f'"{row.run_id}"'])
    instance_controller = GPUInstanceController(get_global_config())
    await instance_controller._release_template_persistent_volume(s, row)
    assert pv.status.phase == "Ready"
    controller = GPUInstancePersistentVolumeController(get_global_config())
    assert "retention" in await controller._blocked_reason(s, pv)
    keep = request(volume={"persistent": {"name": pv.name}})
    await routes.update_gpu_instance(s, ctx, row.id, GPUInstanceUpdate(spec=keep.spec))
    await routes.delete_gpu_instance(s, ctx, row.id, if_match=[f'"{row.run_id}"'])
    await instance_controller._release_row(s, row)
    replacement = await routes.create_gpu_instance(s, ctx, request("replacement"))
    assert replacement.spec.volume.persistent.name == pv.name
    assert (await s.get(ws.Binding, (1, 7))).persistent_volume_id == pv.id
    assert pv.status.phase == "Ready"


@pytest.mark.asyncio
async def test_disabled_account_and_foreign_cluster_blocked(prepared):
    from gpustack.gpu_instances.workspace_gate import enforce

    s, ops, path, proof = prepared
    ctx = await personal(s)
    other = request(volume={"persistent": {"name": proof["volume_name"]}})
    other.cluster_id = 8
    other.owner_principal_id = 1
    with pytest.raises(ConflictException):
        await enforce(s, ctx, other, create=True)
    account = await s.get(Principal, 1)
    account.is_active = False
    await s.commit()
    with pytest.raises(ForbiddenException):
        await routes.create_gpu_instance(s, ctx, request())
    account.is_active = True
    await s.commit()
    assert (await readiness(s, ctx, 7, Response())).ready


@pytest.mark.parametrize(
    "kind", [PrincipalType.SYSTEM, PrincipalType.ORG, PrincipalType.GROUP]
)
@pytest.mark.asyncio
async def test_non_user_principals_are_excluded(workspace, kind):
    s, policy, ops = workspace
    account = Principal(id=5, name="other", kind=kind)
    s.add(account)
    await ws.reserve_on_signup(s, account)
    await s.commit()
    await ws.provision(s, 5, policy, 80)
    assert not await s.get(ws.Binding, (5, 7))
    ops.create_persistent_volume.assert_not_called()


@pytest.mark.asyncio
async def test_inactive_pending_job_resumes_only_after_reactivation(workspace):
    s, policy, ops = workspace
    account = await s.get(Principal, 1)
    await ws.reserve_on_signup(s, account)
    await s.commit()
    account.is_active = False
    await s.commit()
    await ws.provision(s, 1, policy, 80)
    assert (await s.get(ws.Binding, (1, 7))).persistent_volume_id is None
    ops.create_persistent_volume.assert_not_called()
    account.is_active = True
    await s.commit()
    await ws.provision(s, 1, policy, 80)
    assert (await s.get(ws.Binding, (1, 7))).persistent_volume_id


@pytest.mark.asyncio
async def test_confirmed_legacy_choice_waits_for_explicit_retention_edit(workspace):
    s, policy, ops = workspace
    ctx = await personal(s)
    name = "legacy"
    pv = ws.Volume(
        id=17,
        owner_principal_id=1,
        persistent_volume_type_id=4,
        name=name,
        spec=ws.Spec(type_="nfs"),
    )
    template = request(volume={"persistentTemplate": {"name": name, "spec": pv.spec}})
    row = GPUInstance(
        name="old",
        spec=template.spec,
        status=GPUInstanceStatus(phase="Stopped"),
        owner_principal_id=1,
        cluster_id=7,
        persistent_volume_id=17,
    )
    s.add_all([pv, row])
    await s.commit()
    ops.read_persistent_volume.return_value["metadata"]["name"] = name
    path = policy.directory / "choice-7-1.json"
    publish(
        path,
        ws.Choice(
            cluster_id=7,
            owner_principal_id=1,
            volume_id=17,
            volume_name=name,
            volume_type_id=4,
            pvc_uid="claim-1",
        ).model_dump_json(),
    )
    await ws.provision(s, 1, policy, 80)
    assert not await s.get(ws.Binding, (1, 7))
    keep = request(volume={"persistent": {"name": name}})
    await routes.update_gpu_instance(s, ctx, row.id, GPUInstanceUpdate(spec=keep.spec))
    await ws.provision(s, 1, policy, 80)
    assert (await s.get(ws.Binding, (1, 7))).persistent_volume_id == 17
    assert (await readiness(s, ctx, 7, Response())).reason == "quota_unknown"
    ops.create_persistent_volume.assert_not_called()


@pytest.mark.asyncio
async def test_untrusted_evidence_cannot_authorize_a_launch(prepared):
    s, ops, path, proof = prepared
    ctx = await personal(s)
    assert (await readiness(s, ctx, 7, Response())).ready
    path.chmod(0o666)
    assert (await readiness(s, ctx, 7, Response())).reason == "quota_unknown"
    path.chmod(0o640)
    path.parent.chmod(0o770)
    assert (await readiness(s, ctx, 7, Response())).reason == "quota_unknown"
    path.parent.chmod(0o700)
    target = path.rename(path.parent / "other")
    path.symlink_to(target)
    assert (await readiness(s, ctx, 7, Response())).reason == "quota_unknown"


@pytest.mark.asyncio
async def test_system_disk_policy_excludes_org_and_unmanaged_rows(
    prepared, monkeypatch
):
    s, _, _, _ = prepared
    ctx = await personal(s)
    monkeypatch.setenv("GPUSTACK_SYSTEM_DISK_ENABLED", "true")
    s.add(Principal(id=3, name="department", kind=PrincipalType.ORG))
    await s.commit()
    for owner, cid in ((3, 7), (1, 8)):
        obj = request(volume={"ephemeral": {}})
        obj.owner_principal_id = owner
        obj.cluster_id = cid
        assert await routes._validate_create_obj(s, ctx, obj) == (None, False)
    for key in ("CLUSTER_ID", "TYPE_ID", "EVIDENCE_DIR"):
        monkeypatch.delenv("GPUSTACK_PERSONAL_WORK_" + key)
    obj = request(volume={"ephemeral": {}})
    obj.owner_principal_id = 1
    assert await routes._validate_create_obj(s, ctx, obj) == (None, False)


@pytest.mark.asyncio
async def test_system_disk_slots_require_exact_cluster_binding(prepared, monkeypatch):
    session, _, _, proof = prepared
    monkeypatch.setenv("GPUSTACK_SYSTEM_DISK_ENABLED", "true")
    monkeypatch.delenv("GPUSTACK_SYSTEM_DISK_ALLOW_NEW", raising=False)
    for name in ("one", "two"):
        row = GPUInstance(
            owner_principal_id=1, cluster_id=8, name=name, spec=request().spec
        )
        row.system_disk_origin = row.run_id
        session.add(row)
    await session.commit()

    volume = proof["volume_id"]
    await system_disk.admit_new(session, 1, 7, volume)
    for owner, cluster, vid in ((1, 8, volume), (2, 7, volume), (1, 7, volume + 1)):
        with pytest.raises(ConflictException) as conflict:
            await system_disk.admit_new(session, owner, cluster, vid)
        assert "binding changed" in conflict.value.message


@pytest.mark.parametrize("resources", [None, {"localStorage": "5Ti"}])
def test_system_disk_edit_preserves_existing_local_storage(resources):
    original = request(resources={"localStorage": "2Gi"}).spec
    edit = request(resources=resources).spec
    system_disk.platform_storage(edit, original)
    assert edit.resources.local_storage == "2Gi"


def enable_requests(policy, monkeypatch):
    requests = policy.directory / "requests"
    evidence = policy.directory / "evidence"
    evidence.mkdir(mode=0o700)
    monkeypatch.setenv("GPUSTACK_PERSONAL_WORK_EVIDENCE_DIR", str(evidence))
    requests.mkdir(mode=0o700)
    monkeypatch.setenv("GPUSTACK_PERSONAL_WORK_REQUEST_DIR", str(requests))
    return ws.configured()


@pytest.fixture
def automatic(workspace, monkeypatch):
    session, policy, ops = workspace
    policy = enable_requests(policy, monkeypatch)
    claim = ops.read_persistent_volume.return_value
    uid = str(uuid4())
    claim["metadata"]["uid"] = uid
    claim["spec"]["capacity"] = "300G"
    claim["status"]["volume"] = {"name": "pvc-" + uid}
    ops.create_persistent_volume.return_value = deepcopy(claim)
    return session, policy, ops, uid


@pytest.mark.asyncio
async def test_new_claim_uid_survives_restart_and_produces_only_a_request(automatic):
    session, policy, ops, uid = automatic
    claim = ops.read_persistent_volume.return_value
    claim["status"]["phase"] = "Pending"
    await ws.provision(session, 1, policy, 80)
    assert not ops.create_persistent_volume.await_args.kwargs["ignore_existed"]
    assert not list(policy.request_dir.iterdir())
    session.expunge_all()
    row = (await session.exec(select(ws.Volume))).one()
    assert row.status.quota_pvc_uid == uid and row.status.quota_cluster_id == 7
    public = GPUInstancePersistentVolumePublic.model_validate(row, from_attributes=True)
    assert uid not in public.model_dump_json()
    assert public.status.phase == "Pending"
    claim["status"]["phase"] = "Available"
    await ws.provision(session, 1, policy, 80)
    path = policy.request_dir / f"7-1-{row.id}.json"
    content = json.loads(path.read_text())
    assert 0 < content.pop("requested_at") <= time()
    assert content == {
        "cluster_id": 7,
        "owner_principal_id": 1,
        "volume_id": row.id,
        "volume_name": "kb310-c7-u1",
        "volume_type_id": 4,
        "pvc_uid": uid,
        "limit_bytes": 300_000_000_000,
        "nfs_server": "storage",
        "nfs_share": "/personal",
        "nfs_subdirectory": "user-1/${pvc.metadata.name}",
    }
    assert not path.stat().st_mode & 0o022
    assert row.status.phase == "Ready"
    assert not list(policy.directory.iterdir())
    assert (
        await readiness(session, await personal(session), 7, Response())
    ).reason == "quota_unknown"
    path.unlink()
    await ws.provision(session, 1, policy, 80)
    assert not path.exists()
    ops.create_persistent_volume.assert_awaited_once()


@pytest.mark.asyncio
async def test_unwritable_or_conflicting_handoff_does_not_lose_job(automatic):
    session, policy, ops, uid = automatic
    policy.request_dir.chmod(0o770)
    with pytest.raises(ValueError, match="Untrusted"):
        await ws.provision(session, 1, policy, 80)
    session.expunge_all()
    row = (await session.exec(select(ws.Volume))).one()
    assert row.status.phase == "Pending"
    assert row.status.quota_pvc_uid == uid
    policy.request_dir.chmod(0o700)
    path = policy.request_dir / f"7-1-{row.id}.json"
    target = policy.directory / "other"
    publish(target, "unrelated")
    path.symlink_to(target)
    with pytest.raises(ValueError, match="Conflicting"):
        await ws.provision(session, 1, policy, 80)
    assert target.read_text() == "unrelated"
    path.unlink()
    await ws.provision(session, 1, policy, 80)
    assert ws.QuotaRequest.load(path).pvc_uid == uid
    assert row.status.phase == "Ready"
    ops.create_persistent_volume.assert_awaited_once()


@pytest.mark.asyncio
async def test_retry_after_publication_cannot_replace_another_uid(
    automatic, monkeypatch
):
    session, policy, ops, uid = automatic
    update = ws.Volume.update

    async def interrupt(volume, session, data):
        if data["status"].phase == "Ready":
            raise TimeoutError
        await update(volume, session, data)

    with monkeypatch.context() as patch:
        patch.setattr(ws.Volume, "update", interrupt)
        with pytest.raises(TimeoutError):
            await ws.provision(session, 1, policy, 80)

    session.expunge_all()
    (path,) = policy.request_dir.glob("*.json")
    original = ws.QuotaRequest.load(path)
    assert original.pvc_uid == uid
    other = original.model_copy(update={"pvc_uid": str(uuid4())})
    path.write_text(other.model_dump_json())
    with pytest.raises(ValueError, match="Conflicting"):
        await ws.provision(session, 1, policy, 80)
    assert ws.QuotaRequest.load(path) == other

    path.write_text(original.model_dump_json())
    inode = path.stat().st_ino
    await ws.provision(session, 1, policy, 80)
    assert path.stat().st_ino == inode
    row = (await session.exec(select(ws.Volume))).one()
    assert row.status.phase == "Ready"
    ops.create_persistent_volume.assert_awaited_once()


@pytest.mark.asyncio
async def test_conflicting_worker_claim_is_never_adopted(automatic):
    session, policy, ops, _ = automatic
    ops.create_persistent_volume.side_effect = [TimeoutError, FileExistsError]
    for error in (TimeoutError, FileExistsError):
        with pytest.raises(error):
            await ws.provision(session, 1, policy, 80)
        session.expunge_all()
        assert not ops.create_persistent_volume.await_args.kwargs["ignore_existed"]
        assert not list(policy.request_dir.iterdir())
    ops.read_persistent_volume.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["uid", "owner", "volume", "nfs", "rwx", "capacity"])
async def test_inconsistent_new_claim_cannot_issue_request(automatic, change):
    session, policy, ops, _ = automatic
    claim = ops.read_persistent_volume.return_value
    if change == "uid":
        uid = str(uuid4())
        claim["metadata"]["uid"] = uid
        claim["status"]["volume"]["name"] = "pvc-" + uid
    elif change == "owner":
        claim["metadata"]["namespace"] = "gpustack-user-2"
    elif change == "volume":
        claim["status"]["volume"]["name"] = "pvc-" + str(uuid4())
    elif change == "nfs":
        ops.read_persistent_volume_type.return_value["spec"]["nfs"]["share"] = "/other"
    elif change == "rwx":
        claim["spec"]["accessMode"] = "ReadWriteOnce"
    else:
        claim["spec"]["capacity"] = "300Gi"
    if change in ("rwx", "capacity"):
        with pytest.raises(ValueError, match="Unexpected"):
            await ws.provision(session, 1, policy, 80)
    else:
        await ws.provision(session, 1, policy, 80)
    assert not list(policy.request_dir.iterdir())


@pytest.mark.asyncio
async def test_existing_pending_volume_does_not_trigger_quota(automatic):
    session, policy, ops, _ = automatic
    session.add(
        ws.Volume(
            id=11,
            name="kb310-c7-u1",
            owner_principal_id=1,
            creator_id=1,
            persistent_volume_type_id=4,
            spec=ws.Spec(type_="nfs", capacity=str(policy.limit)),
            status=ws.Status(phase="Pending"),
        )
    )
    await session.flush()
    session.add(ws.Binding(owner_principal_id=1, cluster_id=7, persistent_volume_id=11))
    await session.commit()
    session.expunge_all()
    await ws.provision(session, 1, policy, 80)
    ops.create_persistent_volume.assert_not_called()
    assert not list(policy.request_dir.iterdir())


def test_api_payload_cannot_supply_quota_status():
    payload = dict(
        name="kb310-c7-u1",
        spec={"type": "nfs"},
        status={"phase": "Pending", "quotaClusterId": 7},
    )
    for body in [GPUInstancePersistentVolumeCreate, GPUInstancePersistentVolumeUpdate]:
        assert "status" not in body.model_validate(payload).model_dump()


def test_request_directory_must_be_separate_and_not_an_alias(tmp_path, monkeypatch):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    symlink = tmp_path / "alias"
    symlink.symlink_to(evidence)
    monkeypatch.setenv("GPUSTACK_PERSONAL_WORK_CLUSTER_ID", "7")
    monkeypatch.setenv("GPUSTACK_PERSONAL_WORK_TYPE_ID", "4")
    monkeypatch.setenv("GPUSTACK_PERSONAL_WORK_EVIDENCE_DIR", str(evidence))
    for path in ("", "relative", tmp_path, evidence, evidence / "child", symlink):
        monkeypatch.setenv("GPUSTACK_PERSONAL_WORK_REQUEST_DIR", str(path))
        with pytest.raises(ValueError):
            ws.configured()
