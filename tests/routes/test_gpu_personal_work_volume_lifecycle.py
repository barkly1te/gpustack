"""Real SQL, cookie authentication and management routes with an in-memory worker."""

from contextlib import AsyncExitStack
from copy import deepcopy
from secrets import token_urlsafe
from time import time
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
from aiocache import SimpleMemoryCache
from fastapi import FastAPI
from kubernetes_asyncio.client.exceptions import ApiException
from sqlalchemy.ext.asyncio import create_async_engine

from gpustack.api.exceptions import register_handlers
from gpustack.config.config import get_global_config
from gpustack.gpu_instances import cluster_apis, workspaces
from gpustack.gpu_instances.controllers import GPUInstanceController
from gpustack.gpu_instances.workspace_gate import Evidence
from gpustack.routes.routes import api_router
from gpustack.schemas import principals
from gpustack.schemas.cluster_access import ClusterAccess
from gpustack.schemas.gpu_instance_types import GPUInstanceType, GPUInstanceTypeSpec
from gpustack.schemas.gpu_instances import GPUInstance
from gpustack.schemas.principals import Principal, PrincipalMembership, PrincipalType
from gpustack.schemas.request_priority_classes import RequestPriorityClass
from gpustack.schemas.revoked_sessions import RevokedSession
from gpustack.schemas.user_passwords import UserPassword
from gpustack.schemas.workers import Worker, WorkerStateEnum
from gpustack.security import JWTManager
from gpustack.server import cache, db
from gpustack.server.passwords import set_password

READY = "/v2/personal-work-volumes/7/readiness"
VOLUMES = "/v2/gpu-instance-persistent-volumes"
INSTANCES = "/v2/gpu-instances"
CLAIMS = "instancepersistentvolumes"
TYPES = "instancepersistentvolumetypes"
CREATE = {
    "clusterId": 7,
    "name": "train",
    "spec": {
        "type": "cpu",
        "image": "registry.example/test:1",
        "resources": {"cpu": "1", "ram": "2Gi", "localStorage": "2Gi"},
    },
}


class WorkerObjects:
    """Implement the CustomObjectsApi calls below the real ClusterOps client."""

    def __init__(self):
        self.rows = {}
        self.namespaces = {}

    async def read_namespace(self, name):
        if name not in self.namespaces:
            raise ApiException(status=404)
        return self.namespaces[name]

    async def create_namespace(self, body):
        self.namespaces[body.metadata.name] = body

    @staticmethod
    def key(group, version, plural, name, namespace=None, **kwargs):
        assert (group, version) == ("worker.gpustack.ai", "v1")
        assert bool(namespace) == (plural != TYPES)
        return namespace, plural, name

    async def get_namespaced_custom_object(self, **kwargs):
        key = self.key(**kwargs)
        if key not in self.rows:
            raise ApiException(status=404)
        return deepcopy(self.rows[key])

    get_cluster_custom_object = get_namespaced_custom_object

    async def create_namespaced_custom_object(self, body, **kwargs):
        row = deepcopy(body)
        meta = row["metadata"]
        key = self.key(name=meta["name"], **kwargs)
        assert meta.get("namespace") == key[0]
        assert not key[0] or key[0] in self.namespaces
        if key in self.rows:
            raise ApiException(status=409)
        meta["uid"] = str(uuid4())
        meta["resourceVersion"] = "1"
        if key[1] == CLAIMS:
            if workspaces.configured():
                assert row["spec"]["accessMode"] == "ReadWriteMany"
            row["status"] = {
                "phase": "Available",
                "volume": {"name": "pvc-" + meta["uid"]},
            }
        elif key[1] == "instances":
            row["status"] = {"phase": "Ready"}
        self.rows[key] = row
        return deepcopy(row)

    create_cluster_custom_object = create_namespaced_custom_object

    async def patch_namespaced_custom_object(self, body, **kwargs):
        row = await self.get_namespaced_custom_object(**kwargs)
        if kwargs["plural"] == "instances":
            version = row["metadata"]["resourceVersion"]
            assert body.get("metadata", {}).get("resourceVersion") == version
            row["metadata"]["resourceVersion"] = str(int(version) + 1)
            row["metadata"]["labels"].update(body["metadata"].get("labels", {}))
        row["spec"].update(body["spec"])
        if kwargs["plural"] == "instances":
            row["status"]["phase"] = "Stopped" if row["spec"]["stop"] else "Ready"
        self.rows[self.key(**kwargs)] = row
        return deepcopy(row)

    async def delete_namespaced_custom_object(self, **kwargs):
        row = await self.get_namespaced_custom_object(**kwargs)
        if kwargs["plural"] == "instances":
            assert kwargs["body"]["preconditions"]["uid"] == row["metadata"]["uid"]
        return self.rows.pop(self.key(**kwargs))


async def seed(password):
    async with db.engine.begin() as conn:
        for model in (
            Principal,
            PrincipalMembership,
            UserPassword,
            RequestPriorityClass,
            RevokedSession,
            workspaces.Cluster,
            ClusterAccess,
            Worker,
            workspaces.Storage,
            workspaces.Volume,
            workspaces.Binding,
            GPUInstanceType,
            GPUInstance,
        ):
            await conn.run_sync(model.__table__.create)
    async with db.async_session() as session:
        session.add_all(
            [
                Principal(id=1, name="default", kind=PrincipalType.ORG),
                Principal(
                    id=2,
                    name=principals.AUTHENTICATED_PRINCIPAL_NAME,
                    kind=PrincipalType.GROUP,
                ),
                Principal(id=3, name="workspace-admin", is_admin=True),
                RequestPriorityClass(id=1, name="baseline", value=0, is_default=True),
                workspaces.Cluster(
                    id=7,
                    name="gpu",
                    owner_principal_id=1,
                    k8s_options={"gpuInstanceOptions": {}},
                ),
                ClusterAccess(cluster_id=7, principal_id=2),
                Worker(
                    name="one",
                    hostname="one",
                    ip="127.0.0.1",
                    ifname="test",
                    port=80,
                    worker_uuid="worker-one",
                    cluster_id=7,
                    state=WorkerStateEnum.READY,
                ),
                workspaces.Storage(
                    id=4,
                    owner_principal_id=1,
                    name="cephfs-nfs",
                    spec={"nfs": {"server": "storage.example", "share": "/users"}},
                ),
                GPUInstanceType(
                    cluster_id=7,
                    name="cpu",
                    spec=GPUInstanceTypeSpec(),
                    snapshot="test",
                ),
            ]
        )
        await session.flush()
        await set_password(session, 3, password)


async def call(client, method, url, status=200, **kwargs):
    res = await client.request(method, url, **kwargs)
    assert res.status_code == status, (method, url, res.text[:400])
    return res.json() if res.content else None


@pytest_asyncio.fixture
async def platform(tmp_path, monkeypatch):
    monkeypatch.setattr(principals, "_AUTHENTICATED_PRINCIPAL_ID_INITIALIZED", False)
    monkeypatch.setattr(principals, "_AUTHENTICATED_PRINCIPAL_ID", 0)
    monkeypatch.setattr(cache, "cache", SimpleMemoryCache())
    monkeypatch.setenv("GPUSTACK_PERSONAL_WORK_CLUSTER_ID", "7")
    monkeypatch.setenv("GPUSTACK_PERSONAL_WORK_TYPE_ID", "4")
    monkeypatch.setenv("GPUSTACK_PERSONAL_WORK_EVIDENCE_DIR", str(tmp_path))
    monkeypatch.setenv("GPUSTACK_PERSONAL_WORK_LIMIT_BYTES", "8388608")
    objects = WorkerObjects()
    monkeypatch.setattr(
        cluster_apis, "get_k8s_client", lambda **kw: SimpleNamespace(close=AsyncMock())
    )
    monkeypatch.setattr(cluster_apis.ClusterOps, "_crd", lambda self: objects)
    monkeypatch.setattr(cluster_apis.client, "CoreV1Api", lambda _: objects)
    app = FastAPI()
    app.state.server_config = get_global_config()
    app.state.jwt_manager = JWTManager(secret_key=token_urlsafe())
    register_handlers(app)
    app.include_router(api_router)
    async with AsyncExitStack() as stack:
        engine = create_async_engine("sqlite+aiosqlite://")
        stack.push_async_callback(engine.dispose)
        monkeypatch.setattr(db, "engine", engine)
        pwd = token_urlsafe()
        await seed(pwd)

        async def login(username, password):
            client = await stack.enter_async_context(
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app), base_url="https://test.example"
                )
            )
            await call(
                client,
                "POST",
                "/auth/login",
                data={"username": username, "password": password},
            )
            return client

        admin = await login("workspace-admin", pwd)
        students = []
        for name in ("workspace-alice", "workspace-bob"):
            password = token_urlsafe() + "1!aB"
            account = await call(
                admin,
                "POST",
                "/v2/users",
                json={"username": name, "password": password},
            )
            client = await login(name, password)
            assert (await call(client, "GET", READY))["reason"] == "pending"
            students.append((client, account["id"]))
        yield students, objects.rows, admin


async def prepare(client, owner, rows):
    policy = workspaces.configured()
    async with db.async_session() as session:
        await workspaces.provision(session, owner, policy, 80)
    status = await call(client, "GET", READY)
    assert not status["ready"] and status["reason"] == "quota_unknown", status
    await call(client, "POST", INSTANCES, 409, json=CREATE)
    vid = status["binding"]["volume_id"]
    vol = await call(client, "GET", f"{VOLUMES}/{vid}")
    assert vol["owner_principal_id"] == owner
    ns, name = f"gpustack-user-{owner}", vol["name"]
    assert name == f"kb310-c7-u{owner}"
    claim = rows[ns, CLAIMS, name]
    storage_type = f"gpustack.user-{owner}.cephfs-nfs"
    assert claim["spec"]["type"] == storage_type
    nfs = rows[None, TYPES, storage_type]["spec"]["nfs"]
    assert nfs["subDirectory"] == f"user-{owner}/" + "${pvc.metadata.name}"
    proof = Evidence(
        cluster_id=7,
        owner_principal_id=owner,
        volume_id=vid,
        volume_type_id=4,
        volume_name=name,
        pvc_uid=claim["metadata"]["uid"],
        limit_bytes=8388608,
        shared_write=True,
        verified_at=int(time()),
    )
    path = policy.directory / f"7-{owner}-{vid}.json"
    path.touch(mode=0o640)
    path.write_text(proof.model_dump_json())
    assert await call(client, "GET", READY) == {
        "cluster_id": 7,
        "enabled": True,
        "mount_path": "/workspace",
        "binding": {
            "cluster_id": 7,
            "state": "bound",
            "error_code": None,
            "volume_id": vid,
        },
        "quota_status": "verified",
        "limit_bytes": proof.limit_bytes,
        "ready": True,
        "reason": None,
    }
    return proof


@pytest.mark.asyncio
async def test_personal_workspace_lifecycle(platform):
    ((a, alice), (b, bob)), rows, admin = platform
    wa, wb = await prepare(a, alice, rows), await prepare(b, bob, rows)
    assert wa.volume_id != wb.volume_id
    controller = GPUInstanceController(get_global_config())
    controller._requeue_after = lambda *args: None
    ids = []
    for client, proof in [(a, wa), (b, wb)]:
        body = deepcopy(CREATE)
        if client is b:
            body["spec"]["volumeMount"] = "/workspace"
        inst = await call(client, "POST", INSTANCES, json=body)
        ids.append(inst["id"])
        assert inst["owner_principal_id"] == proof.owner_principal_id
        ref = inst["spec"]["volume"]["persistent"]["name"]
        assert ref == proof.volume_name and inst["spec"]["volumeMount"] == "/workspace"
        await controller._reconcile_instance(inst["id"], {})
        data = await call(client, "GET", f"{INSTANCES}/{inst['id']}")
        assert data["status"]["phase"] == "Ready", data
        assert data["clusterId"] == 7
        assert (
            data["status"]["namespace"] == f"gpustack-user-{proof.owner_principal_id}"
        )
        worker = rows[data["status"]["namespace"], "instances", "train"]
        assert worker["spec"]["volume"]["persistent"]["name"] == proof.volume_name
        assert worker["spec"]["volumeMount"] == "/workspace"

    instance = f"{INSTANCES}/{ids[0]}"
    volume = f"{VOLUMES}/{wa.volume_id}"
    before = await call(a, "GET", instance)
    assert [v["id"] for v in (await call(b, "GET", VOLUMES))["items"]] == [wb.volume_id]
    for url in [instance, volume]:
        await call(b, "GET", url, 404)
        await call(b, "DELETE", url, 403)
    await call(b, "PUT", instance + "/stop", 403)
    await call(a, "DELETE", volume, 409)
    await call(
        a, "POST", VOLUMES, 409, json={"name": "second", "spec": {"type": "cephfs-nfs"}}
    )
    await call(b, "POST", INSTANCES, 422, json={**CREATE, "owner_principal_id": alice})
    for override in (
        {"volumeMount": "/tmp"},
        {"volume": {"persistent": {"name": wb.volume_name}}},
        {"volume": {"persistent": {"name": wa.volume_name}}},
    ):
        await call(
            a,
            "POST",
            INSTANCES,
            422,
            json={**CREATE, "name": "second", "spec": {**CREATE["spec"], **override}},
        )

    async def settle():
        for _ in range(2):
            await controller._reconcile_instance(ids[0], {})

    missing = await call(a, "PUT", instance + "/stop", 409)
    assert missing == {
        "code": 409,
        "reason": "Conflict",
        "message": "Run changed or runId missing. Refresh before stopping.",
        "details": {"code": "instance_run_mismatch"},
    }
    stop = {"runId": before["runId"]}
    await call(a, "PUT", instance + "/stop", 202, json=stop)
    await settle()
    assert (await call(a, "GET", instance))["status"]["phase"] == "Stopped"
    await call(b, "PUT", instance + "/start", 403)
    edited = deepcopy(before["spec"])
    edited["volume"]["persistent"]["name"] = wb.volume_name
    await call(a, "PUT", instance, 422, json={"spec": edited})
    ns = f"gpustack-user-{alice}"
    metadata = rows[ns, CLAIMS, wa.volume_name]["metadata"]
    metadata["uid"] = str(uuid4())
    await call(a, "PUT", instance + "/start", 409)
    metadata["uid"] = wa.pvc_uid
    await call(a, "PUT", instance + "/start", 202)
    # Replacement between server acceptance and worker dispatch must block resume.
    metadata["uid"] = str(uuid4())
    await controller._reconcile_instance(ids[0], {})
    assert rows[ns, "instances", "train"]["spec"]["stop"] is True
    metadata["uid"] = wa.pvc_uid
    await settle()
    resumed = await call(a, "GET", instance)
    assert resumed["status"]["phase"] == "Ready", resumed
    assert resumed["environmentId"] == before["environmentId"]
    assert resumed["runId"] != before["runId"]
    stale = await call(a, "PUT", instance + "/stop", 409, json=stop)
    assert stale == missing
    await settle()
    assert (await call(a, "GET", instance))["status"]["phase"] == "Ready"
    assert not rows[ns, "instances", "train"]["spec"]["stop"]
    await call(a, "DELETE", instance, 409, headers=delete_headers(before))
    await call(a, "DELETE", instance, 202, headers=delete_headers(resumed))
    await settle()
    await call(a, "GET", instance, 404)
    assert (ns, "instances", "train") not in rows
    assert rows[ns, CLAIMS, wa.volume_name]["metadata"]["uid"] == wa.pvc_uid
    await call(a, "DELETE", volume, 409)
    replacement = await call(a, "POST", INSTANCES, json=CREATE)
    assert replacement["environmentId"] != before["environmentId"]
    assert replacement["spec"]["volume"] == before["spec"]["volume"]
    assert (await call(b, "GET", f"{INSTANCES}/{ids[1]}"))["status"]["phase"] == "Ready"
    for active in (False, True):
        await call(
            admin, "PATCH", f"/v2/users/{alice}/activation", json={"is_active": active}
        )
        state = await call(a, "GET", READY, 200 if active else 403)
        if active:
            assert state["ready"] and state["binding"]["volume_id"] == wa.volume_id


@pytest.mark.asyncio
async def test_claim_identity_must_match_worker_and_evidence(platform):
    ((a, alice), (_, bob)), rows, _ = platform
    proof = await prepare(a, alice, rows)
    claim = rows[f"gpustack-user-{alice}", CLAIMS, proof.volume_name]
    storage = rows[None, TYPES, claim["spec"]["type"]]
    storage["metadata"]["namespace"] = ""
    other = f"gpustack.user-{bob}.cephfs-nfs"
    for obj, key, changed, reason in (
        (claim["metadata"], "name", "wrong", "storage_mismatch"),
        (claim["metadata"], "namespace", f"gpustack-user-{bob}", "storage_mismatch"),
        (claim["metadata"], "uid", str(uuid4()), "quota_unknown"),
        (claim["spec"], "type", other, "storage_mismatch"),
        (claim["spec"], "accessMode", "ReadWriteOnce", "shared_write_unavailable"),
        (claim["status"], "phase", "Pending", "storage_mismatch"),
        (
            storage["spec"]["nfs"],
            "subDirectory",
            "default/${pvc.metadata.name}",
            "storage_mismatch",
        ),
        (storage["metadata"], "name", other, "storage_mismatch"),
        (storage["metadata"], "namespace", f"gpustack-user-{bob}", "storage_mismatch"),
    ):
        original = obj[key]
        obj[key] = changed
        state = await call(a, "GET", READY)
        assert not state["ready"] and state["reason"] == reason, (key, state)
        await call(a, "POST", INSTANCES, 409, json=CREATE)
        obj[key] = original
    assert (await call(a, "GET", READY))["ready"]


@pytest.mark.asyncio
async def test_persistent_system_disk_lifetime(platform, monkeypatch):
    ((a, alice), (b, _)), rows, _ = platform
    proof = await prepare(a, alice, rows)
    flag = "GPUSTACK_SYSTEM_DISK_ENABLED"
    monkeypatch.delenv(flag, raising=False)
    old = await call(a, "POST", INSTANCES, json={**CREATE, "name": "old"})
    assert old["systemDiskPersistent"] is False
    monkeypatch.setenv(flag, "true")
    controller = GPUInstanceController(get_global_config())
    controller._requeue_after = lambda *args: None
    ns = f"gpustack-user-{alice}"
    await controller._reconcile_instance(old["id"], {})
    assert "GPUSTACK_SYSTEM_DISK_ORIGIN" not in str(rows[ns, "instances", "old"])
    await call(a, "POST", INSTANCES, 422, json=CREATE)
    request = deepcopy(CREATE)
    request["spec"]["image"] = "registry.example/test@sha256:" + "a" * 64
    for field in ({"systemDiskPersistent": False}, {"system_disk_origin": uuid4().hex}):
        await call(a, "POST", INSTANCES, 422, json={**request, **field})
    for changes in (
        {"privileged": True},
        {"additionalVolumes": [{"mountPath": "/home"}]},
        {"image": "tag@sha256:" + "a" * 63},
        {"image": "tag@sha256:" + "g" * 64},
        {"image": "@sha256:" + "a" * 64},
        {"volumeMounts": [{"mountPath": "/home"}]},
        {"securityContext": {"privileged": True}},
        {"volumes": [{"hostPath": "/tmp"}]},
        {"env": [{"name": "GPUSTACK_DISK_DESCRIPTOR", "value": "forged"}]},
    ):
        await call(
            a,
            "POST",
            INSTANCES,
            422,
            json={**request, "spec": {**request["spec"], **changes}},
        )
    created = await call(a, "POST", INSTANCES, json=request)
    iid = created["id"]
    url = f"{INSTANCES}/{iid}"
    assert created["systemDiskPersistent"] is True
    assert not created["spec"].get("env")
    assert "systemDiskOrigin" not in created and "system_disk_origin" not in created
    assert (await call(a, "GET", url))["systemDiskPersistent"] is True
    listed = {
        i["name"]: i["systemDiskPersistent"]
        for i in (await call(a, "GET", INSTANCES))["items"]
    }
    assert listed == {"old": False, "train": True}
    origin = created["runId"]

    async def settle():
        for _ in range(2):
            await controller._reconcile_instance(iid, {})

    def verify_worker(run):
        spec = rows[ns, "instances", "train"]["spec"]
        assert spec["image"] == request["spec"]["image"]
        assert spec["volume"]["persistent"]["name"] == proof.volume_name
        assert spec["env"] == [
            {"name": "GPUSTACK_ENVIRONMENT_ID", "value": created["environmentId"]},
            {"name": "GPUSTACK_RUN_ID", "value": run},
            {"name": "GPUSTACK_SYSTEM_DISK_ORIGIN", "value": origin},
        ]

    await settle()
    verify_worker(origin)
    await call(a, "PUT", url + "/stop", 202, json={"runId": origin})
    await settle()
    await call(b, "PUT", url + "/start", 403)
    for change in (
        {"image": "registry.example/test@sha256:" + "b" * 64},
        {"volume": None},
        {"volumeMount": "/other"},
        {"additional_volumes": [{"mountPath": "/home"}]},
        {"privileged": True},
        {"env": [{"name": "GPUSTACK_SYSTEM_DISK_ORIGIN", "value": origin}]},
    ):
        await call(a, "PUT", url, 422, json={"spec": {**created["spec"], **change}})
    updated = await call(
        a, "PUT", url, json={"spec": {**created["spec"], "command": ["bash"]}}
    )
    assert updated["systemDiskPersistent"] and updated["runId"] == origin
    monkeypatch.delenv(flag)
    await call(a, "PUT", url + "/start", 409)
    assert (await call(a, "GET", url))["systemDiskPersistent"] is True
    monkeypatch.setenv(flag, "true")
    with monkeypatch.context() as env:
        for key in ("CLUSTER_ID", "TYPE_ID", "LIMIT_BYTES", "EVIDENCE_DIR"):
            env.delenv("GPUSTACK_PERSONAL_WORK_" + key)
        await call(a, "PUT", url + "/start", 409)
    started = await call(a, "PUT", url + "/start", 202)
    assert started["runId"] != origin
    monkeypatch.setenv(flag, "false")
    await controller._reconcile_instance(iid, {})
    assert rows[ns, "instances", "train"]["spec"]["stop"]
    monkeypatch.setenv(flag, "true")
    await settle()
    verify_worker(started["runId"])
    assert (await call(a, "GET", url))["status"]["phase"] == "Ready"
    monkeypatch.setenv(flag, "false")
    await call(a, "DELETE", url, 409, headers=delete_headers(created))
    await call(a, "DELETE", url, 202, headers=delete_headers(started))
    await settle()
    assert (ns, "instances", "train") not in rows
    assert rows[ns, CLAIMS, proof.volume_name]["metadata"]["uid"] == proof.pvc_uid
    monkeypatch.setenv(flag, "true")
    replacement = await call(a, "POST", INSTANCES, json=request)
    assert replacement["environmentId"] != created["environmentId"]
    assert replacement["runId"] != origin


@pytest.mark.asyncio
async def test_reopen_then_revoke_cannot_strand_a_running_worker(platform):
    ((a, alice), _), rows, _ = platform
    proof = await prepare(a, alice, rows)
    controller = GPUInstanceController(get_global_config())
    controller._requeue_after = lambda *args: None
    inst = await call(a, "POST", INSTANCES, json=CREATE)
    url = f"{INSTANCES}/{inst['id']}"

    async def reconcile(count=1):
        for _ in range(count):
            await controller._reconcile_instance(inst["id"], {})

    await reconcile()
    await call(a, "PUT", url + "/stop", 202, json={"runId": inst["runId"]})
    await reconcile(2)
    run = await call(a, "PUT", url + "/start", 202)
    await reconcile()
    policy = workspaces.configured()
    (policy.directory / f"7-{alice}-{proof.volume_id}.json").unlink()
    await reconcile(2)
    assert (await call(a, "GET", url))["status"]["phase"] == "Ready"
    await call(a, "PUT", url + "/stop", 202, json={"runId": run["runId"]})
    await reconcile(2)
    assert (await call(a, "GET", url))["status"]["phase"] == "Stopped"
    await call(a, "PUT", url + "/start", 409)


@pytest.mark.asyncio
async def test_binding_survives_disabled_policy(platform, monkeypatch):
    ((a, alice), _), rows, _ = platform
    proof = await prepare(a, alice, rows)
    controller = GPUInstanceController(get_global_config())
    controller._requeue_after = lambda *args: None
    inst = await call(a, "POST", INSTANCES, json=CREATE)
    url = f"{INSTANCES}/{inst['id']}"
    await controller._reconcile_instance(inst["id"], {})
    await call(a, "PUT", url + "/stop", 202, json={"runId": inst["runId"]})
    for _ in range(2):
        await controller._reconcile_instance(inst["id"], {})
    ns = f"gpustack-user-{alice}"
    del rows[ns, "instances", "train"], rows[ns, CLAIMS, proof.volume_name]
    for field in ("CLUSTER_ID", "TYPE_ID", "EVIDENCE_DIR", "LIMIT_BYTES"):
        monkeypatch.delenv("GPUSTACK_PERSONAL_WORK_" + field)
    await call(a, "PUT", url + "/start", 409)
    async with db.async_session() as session:
        session.add(
            workspaces.Cluster(
                id=8,
                name="second",
                owner_principal_id=1,
                k8s_options={"gpuInstanceOptions": {}},
            )
        )
        session.add(ClusterAccess(cluster_id=8, principal_id=2))
        await session.commit()
    await call(
        a,
        "POST",
        INSTANCES,
        409,
        json={
            **CREATE,
            "clusterId": 8,
            "name": "other",
            "spec": inst["spec"],
        },
    )
    assert (ns, CLAIMS, proof.volume_name) not in rows


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "release, delete", [(False, False), (True, False), (True, True)]
)
async def test_reopen_legacy_preserves_claim(platform, release, delete):
    ((a, alice), _), rows, _ = platform
    proof = await prepare(a, alice, rows)
    inst = await call(a, "POST", INSTANCES, json=CREATE)
    url = f"{INSTANCES}/{inst['id']}"
    controller = GPUInstanceController(get_global_config())
    controller._requeue_after = lambda *args: None
    await controller._reconcile_instance(inst["id"], {})
    async with db.async_session() as session:
        obj = await session.get(GPUInstance, inst["id"])
        spec = obj.spec.model_dump()
        spec["volume"] = {
            "persistentTemplate": {
                "name": proof.volume_name,
                "releaseWithInstance": release,
                "spec": {"type": "cephfs-nfs", "capacity": "8Mi"},
            }
        }
        obj.spec = type(obj.spec).model_validate(spec)
        await session.commit()
    # Upgrade a running pre-identity Worker. A different mount cannot
    # qualify for the legacy exception, even with the right instance label.
    worker = rows[f"gpustack-user-{alice}", "instances", "train"]["spec"]
    worker.pop("env")
    worker["volumeMount"] = "/other"
    await call(a, "PUT", url + "/stop", 202, json={"runId": inst["runId"]})
    await controller._reconcile_instance(inst["id"], {})
    assert not worker.get("stop")
    worker["volumeMount"] = "/workspace"
    worker["volume"]["persistent"]["name"] = "other"
    await controller._reconcile_instance(inst["id"], {})
    assert not worker.get("stop")
    worker["volume"]["persistent"]["name"] = proof.volume_name
    for _ in range(2):
        await controller._reconcile_instance(inst["id"], {})
    assert (await call(a, "GET", url))["status"]["phase"] == "Stopped"
    ns = f"gpustack-user-{alice}"
    if release:
        await call(a, "PUT", url + "/start", 422)
        conflict = await call(a, "DELETE", url, 409, headers=delete_headers(inst))
        assert conflict == {
            "code": 409,
            "reason": "Conflict",
            "message": "Retain the legacy volume before deletion (releaseWithInstance)",
            "details": {"code": "legacy_volume_release"},
        }
        await call(a, "PUT", url, json={"spec": inst["spec"]})
    if delete:
        await call(a, "DELETE", url, 202, headers=delete_headers(inst))
        for _ in range(2):
            await controller._reconcile_instance(inst["id"], {})
        await call(a, "GET", url, 404)
        assert rows[ns, CLAIMS, proof.volume_name]["metadata"]["uid"] == proof.pvc_uid
        return
    meta = rows[ns, CLAIMS, proof.volume_name]["metadata"]
    meta["uid"] = str(uuid4())
    await call(a, "PUT", url + "/start", 409)
    meta["uid"] = proof.pvc_uid
    await call(a, "PUT", url + "/start", 202)
    for _ in range(2):
        await controller._reconcile_instance(inst["id"], {})
    result = await call(a, "GET", url)
    assert result["status"]["phase"] == "Ready"
    assert result["spec"]["volume"] == inst["spec"]["volume"]
    assert result["spec"]["volumeMount"] == "/workspace"
    assert rows[ns, CLAIMS, proof.volume_name]["metadata"]["uid"] == proof.pvc_uid


@pytest.mark.asyncio
async def test_offline_deletion_reserves_name_and_never_adopts_stale_worker(
    platform, monkeypatch
):
    ((a, alice), _), rows, _ = platform
    await prepare(a, alice, rows)
    monkeypatch.setenv("GPUSTACK_SYSTEM_DISK_ENABLED", "true")
    body = deepcopy(CREATE)
    body["spec"]["image"] = "registry.example/test@sha256:" + "a" * 64
    ctl = GPUInstanceController(get_global_config())
    ctl._requeue_after = lambda *args: None
    inst = await call(a, "POST", INSTANCES, json=body)
    url = f"{INSTANCES}/{inst['id']}"
    key = (f"gpustack-user-{alice}", "instances", "train")
    await ctl._reconcile_instance(inst["id"], {})
    original = deepcopy(rows[key])
    await call(a, "DELETE", url, 202, headers=delete_headers(inst))
    ctl._deleting_unreachable_tolerance = 0
    with monkeypatch.context() as ctx:
        ctx.setattr(
            ctl, "_cluster_unreachable_reason", AsyncMock(return_value="offline")
        )
        await ctl._reconcile_instance(inst["id"], {})
        assert (await call(a, "GET", url))["status"]["phase"] == "Deleting"
        await call(a, "POST", INSTANCES, 409, json=body)
    for _ in range(2):
        await ctl._reconcile_instance(inst["id"], {})
    assert key not in rows
    rows[key] = original
    body["spec"]["image"] = "registry.example/test@sha256:" + "b" * 64
    new = await call(a, "POST", INSTANCES, json=body)
    await ctl._reconcile_instance(new["id"], {})
    public = await call(a, "GET", f"{INSTANCES}/{new['id']}")
    assert public["status"]["phase"] == "CreateFailed"
    assert rows[key] == original


@pytest.mark.asyncio
async def test_cancel_withdrawn_launch_and_reject_foreign_worker_run(platform):
    ((a, alice), _), rows, _ = platform
    proof = await prepare(a, alice, rows)
    ctl = GPUInstanceController(get_global_config())
    ctl._requeue_after = lambda *args: None
    inst = await call(a, "POST", INSTANCES, json=CREATE)
    url = f"{INSTANCES}/{inst['id']}"
    key = (f"gpustack-user-{alice}", "instances", "train")
    await ctl._reconcile_instance(inst["id"], {})
    await call(a, "PUT", url + "/stop", 202, json={"runId": inst["runId"]})
    other = next(v for v in rows[key]["spec"]["env"] if v["name"] == "GPUSTACK_RUN_ID")
    other["value"] = uuid4().hex
    await ctl._reconcile_instance(inst["id"], {})
    assert not rows[key]["spec"].get("stop")
    other["value"] = inst["runId"]
    for _ in range(2):
        await ctl._reconcile_instance(inst["id"], {})
    new = await call(a, "PUT", url + "/start", 202)
    (workspaces.configured().directory / f"7-{alice}-{proof.volume_id}.json").unlink()
    await ctl._reconcile_instance(inst["id"], {})
    await call(a, "PUT", url + "/stop", 202, json={"runId": new["runId"]})
    await ctl._reconcile_instance(inst["id"], {})
    assert (await call(a, "GET", url))["status"]["phase"] == "Stopped"
    evidence = workspaces.configured().directory / f"7-{alice}-{proof.volume_id}.json"
    evidence.touch(mode=0o640)
    evidence.write_text(proof.model_dump_json())
    await call(a, "PUT", url + "/start", 202)
    for _ in range(2):
        await ctl._reconcile_instance(inst["id"], {})
    assert (await call(a, "GET", url))["status"]["phase"] == "Ready"


@pytest.mark.asyncio
@pytest.mark.parametrize("revoke", [False, True])
async def test_operator_stop_after_dispatch_is_not_replayed(platform, revoke):
    ((a, alice), _), rows, _ = platform
    proof = await prepare(a, alice, rows)
    ctl = GPUInstanceController(get_global_config())
    ctl._requeue_after = lambda *args: None
    inst = await call(a, "POST", INSTANCES, json=CREATE)
    url = f"{INSTANCES}/{inst['id']}"
    key = (f"gpustack-user-{alice}", "instances", "train")
    await ctl._reconcile_instance(inst["id"], {})
    await call(a, "PUT", url + "/stop", 202, json={"runId": inst["runId"]})
    for _ in range(2):
        await ctl._reconcile_instance(inst["id"], {})
    launch = await call(a, "PUT", url + "/start", 202)
    old_run = next(
        v for v in rows[key]["spec"]["env"] if v["name"] == "GPUSTACK_RUN_ID"
    )
    old_run["value"] = uuid4().hex
    unrelated = deepcopy(rows[key])
    await ctl._reconcile_instance(inst["id"], {})
    assert rows[key] == unrelated
    old_run["value"] = inst["runId"]
    await ctl._reconcile_instance(inst["id"], {})
    assert (await call(a, "GET", url))["status"]["phase"] == "Starting"
    assert {"name": "GPUSTACK_RUN_ID", "value": launch["runId"]} in rows[key]["spec"][
        "env"
    ]
    # The operator can stop this exact launch before the server observes Ready.
    rows[key]["spec"]["stop"] = True
    rows[key]["status"]["phase"] = "Stopped"
    stopped = deepcopy(rows[key])
    if revoke:
        directory = workspaces.configured().directory
        (directory / f"7-{alice}-{proof.volume_id}.json").unlink()
    for _ in range(2):
        await ctl._reconcile_instance(inst["id"], {})
    assert rows[key] == stopped
    result = await call(a, "GET", url)
    assert result["status"]["phase"] == "Stopped"
    assert result["runId"] == launch["runId"]


@pytest.mark.asyncio
async def test_observe_legacy_worker_stop_only_for_existing_instance(platform):
    ((a, alice), _), rows, _ = platform
    await prepare(a, alice, rows)
    ctl = GPUInstanceController(get_global_config())
    ctl._requeue_after = lambda *args: None
    inst = await call(a, "POST", INSTANCES, json=CREATE)
    url = f"{INSTANCES}/{inst['id']}"
    key = (f"gpustack-user-{alice}", "instances", "train")
    await ctl._reconcile_instance(inst["id"], {})
    worker = rows[key]
    worker["spec"].pop("env")
    worker["spec"]["stop"] = True
    worker["status"]["phase"] = "Stopped"
    original = deepcopy(worker)
    for change in ({"name": "other"}, {"labels": {}}):
        worker["metadata"] = {**original["metadata"], **change}
        await ctl._reconcile_instance(inst["id"], {})
        assert (await call(a, "GET", url))["status"]["phase"] == "Ready"
    worker["metadata"] = original["metadata"]
    for change in (
        {"image": "registry.example/wrong:1"},
        {"volume": {"persistent": {"name": "wrong"}}},
        {"volumeMount": "/other"},
        {"env": [{"name": "GPUSTACK_RUN_ID", "value": uuid4().hex}]},
    ):
        worker["spec"] = {**original["spec"], **change}
        await ctl._reconcile_instance(inst["id"], {})
        assert (await call(a, "GET", url))["status"]["phase"] == "Ready"
    rows[key] = deepcopy(original)
    await ctl._reconcile_instance(inst["id"], {})
    assert (await call(a, "GET", url))["status"]["phase"] == "Stopped"
    assert rows[key] == original
    # Even a matching label cannot authorize adopting a legacy object on create.
    other = await call(a, "POST", INSTANCES, json={**CREATE, "name": "new"})
    original["metadata"]["name"] = "new"
    original["metadata"]["labels"]["gpustack.ai/instance-id"] = str(other["id"])
    original["spec"]["stop"] = False
    original["status"]["phase"] = "Ready"
    new_key = (key[0], "instances", "new")
    rows[new_key] = deepcopy(original)
    await ctl._reconcile_instance(other["id"], {})
    assert rows[new_key] == original
    assert (await call(a, "GET", f"{INSTANCES}/{other['id']}"))["status"][
        "phase"
    ] == "CreateFailed"


def delete_headers(instance):
    return {"If-Match": f'"{instance["runId"]}"'}


async def unmanaged(platform, monkeypatch, *, persistent=False):
    ((client, owner), (other, _)), rows, _ = platform
    for key in ("CLUSTER_ID", "TYPE_ID", "LIMIT_BYTES", "EVIDENCE_DIR"):
        monkeypatch.delenv("GPUSTACK_PERSONAL_WORK_" + key)
    body = deepcopy(CREATE)
    body["spec"]["volume"] = (
        {
            "persistentTemplate": {
                "name": "ordinary",
                "spec": {"type": "cephfs-nfs"},
                "releaseWithInstance": False,
            }
        }
        if persistent
        else {"ephemeral": {"capacity": "2Gi"}}
    )
    body["spec"]["env"] = [{"name": "LANG", "value": "C"}]
    inst = await call(client, "POST", INSTANCES, json=body)
    url = f"{INSTANCES}/{inst['id']}"
    ctl = GPUInstanceController(get_global_config())
    ctl._requeue_after = lambda *args: None

    async def reconcile(count=1):
        for _ in range(count):
            await ctl._reconcile_instance(inst["id"], {})

    def worker():
        return rows[f"gpustack-user-{owner}", "instances", "train"]

    await reconcile()
    assert (await call(client, "GET", url))["status"]["phase"] == "Ready"
    await call(client, "PUT", url + "/stop", 202, json={"runId": inst["runId"]})
    await reconcile(2)
    assert (await call(client, "GET", url))["status"]["phase"] == "Stopped"
    return client, other, inst, url, reconcile, worker


@pytest.mark.asyncio
@pytest.mark.parametrize("persistent", [False, True])
async def test_stop_does_not_adopt_an_older_stopped_run(
    platform, monkeypatch, persistent
):
    a, _, old, url, reconcile, worker = await unmanaged(
        platform, monkeypatch, persistent=persistent
    )
    stale = deepcopy(worker())
    launch = await call(a, "PUT", url + "/start", 202, json={"runId": old["runId"]})
    await reconcile(2)
    assert (await call(a, "GET", url))["status"]["phase"] == "Ready"
    current = deepcopy(worker())
    await call(a, "PUT", url + "/stop", 202, json={"runId": launch["runId"]})

    # Even a fresh worker revision can carry the wrong stopped launch.
    version = int(current["metadata"]["resourceVersion"])
    stale["metadata"]["resourceVersion"] = str(version + 1)
    worker().update(deepcopy(stale))
    await reconcile(2)
    held = await call(a, "GET", url)
    assert held["status"]["phase"] == "Stopping"
    assert not held["status"].get("startSourceRunId")
    assert worker() == stale

    current["metadata"]["resourceVersion"] = str(version + 2)
    worker().update(current)
    await reconcile(2)
    stopped = await call(a, "GET", url)
    assert stopped["status"]["phase"] == "Stopped"
    assert stopped["runId"] == launch["runId"]
    await call(a, "PUT", url + "/start", 202, json={"runId": launch["runId"]})
    await reconcile(2)
    assert (await call(a, "GET", url))["status"]["phase"] == "Ready"


@pytest.mark.asyncio
async def test_restart_requires_the_confirmed_stopped_run_when_supplied(
    platform, monkeypatch
):
    a, b, old, url, reconcile, worker = await unmanaged(platform, monkeypatch)
    # Legacy clients may restart without a request body.
    newer = await call(a, "PUT", url + "/start", 202)
    await reconcile(2)
    expected = {"runId": newer["runId"]}
    await call(a, "PUT", url + "/stop", 202, json=expected)
    await reconcile(2)
    stopped = await call(a, "GET", url)
    assert stopped["status"]["phase"] == "Stopped"
    stopped_worker = deepcopy(worker())

    await call(b, "PUT", url + "/start", 403, json=expected)
    conflict = await call(a, "PUT", url + "/start", 409, json={"runId": old["runId"]})
    assert conflict["details"] == {"code": "instance_run_mismatch"}
    assert await call(a, "GET", url) == stopped
    assert worker() == stopped_worker

    started = await call(a, "PUT", url + "/start", 202, json=expected)
    assert started["runId"] != newer["runId"]
    await reconcile(2)
    assert (await call(a, "GET", url))["status"]["phase"] == "Ready"


@pytest.mark.asyncio
@pytest.mark.parametrize("persistent", [False, True])
async def test_delete_requires_current_quoted_run(platform, monkeypatch, persistent):
    a, b, old, url, reconcile, worker = await unmanaged(
        platform, monkeypatch, persistent=persistent
    )
    run = await call(a, "PUT", url + "/start", 202)
    await reconcile(2)
    assert (await call(a, "GET", url))["status"]["phase"] == "Ready"
    current = delete_headers(run)
    await call(b, "DELETE", url, 403, headers=current)
    for headers in (
        delete_headers(old),
        {},
        {"If-Match": "*"},
        {"If-Match": run["runId"]},
        {"If-Match": "W/" + current["If-Match"]},
        {"If-Match": current["If-Match"] + ", " + delete_headers(old)["If-Match"]},
        [("If-Match", current["If-Match"])] * 2,
    ):
        conflict = await call(a, "DELETE", url, 409, headers=headers)
        assert conflict == {
            "code": 409,
            "reason": "Conflict",
            "message": "If-Match must contain the current quoted runId. Refresh before deleting.",
            "details": {"code": "instance_run_mismatch"},
        }
    await reconcile()
    assert worker()["status"]["phase"] == "Ready"
    await call(a, "DELETE", url, 202, headers=current)
    await reconcile(2)
    await call(a, "GET", url, 404)


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [True, False])
async def test_ephemeral_start_does_not_override_stop(platform, monkeypatch, cancel):
    a, _, old, url, reconcile, worker = await unmanaged(platform, monkeypatch)
    run = await call(a, "PUT", url + "/start", 202)
    worker()["metadata"]["labels"]["gpustack.ai/run-id"] = uuid4().hex
    unrelated = deepcopy(worker())
    await reconcile()
    assert worker() == unrelated
    worker()["metadata"]["labels"]["gpustack.ai/run-id"] = old["runId"]
    await reconcile()
    assert not worker()["spec"]["stop"]
    assert (await call(a, "GET", url))["status"]["phase"] == "Starting"
    worker()["status"]["phase"] = "Stopped"
    if cancel:
        await call(a, "PUT", url + "/stop", 202, json={"runId": run["runId"]})
        await reconcile()
        assert worker()["spec"]["stop"] is True
        assert (await call(a, "GET", url))["status"]["phase"] == "Stopping"
    else:
        worker()["spec"]["stop"] = True
    stopped = deepcopy(worker())
    await reconcile(3)
    assert worker() == stopped
    assert (await call(a, "GET", url))["status"]["phase"] == "Stopped"
    assert worker()["spec"]["env"] == [{"name": "LANG", "value": "C"}]
    assert worker()["metadata"]["labels"]["gpustack.ai/run-id"] == run["runId"]


@pytest.mark.asyncio
async def test_inflight_legacy_claim_only_observed(platform, monkeypatch):
    a, _, _, url, reconcile, worker = await unmanaged(
        platform, monkeypatch, persistent=True
    )
    await call(a, "PUT", url + "/start", 202)
    await reconcile()
    original = deepcopy(worker())
    original["spec"]["env"] = [{"name": "LANG", "value": "C"}]
    original["metadata"]["labels"].pop("gpustack.ai/run-id", None)
    worker().update(deepcopy(original))
    worker()["spec"]["volumeMount"] = "/other"
    await reconcile()
    assert (await call(a, "GET", url))["status"]["phase"] == "Starting"
    worker().update(deepcopy(original))
    await reconcile()
    assert worker() == original
    assert (await call(a, "GET", url))["status"]["phase"] == "Ready"


@pytest.mark.asyncio
async def test_unmanaged_mount_edit_cannot_strand_instance(platform, monkeypatch):
    a, _, old, url, reconcile, worker = await unmanaged(
        platform, monkeypatch, persistent=True
    )
    await call(
        a, "PUT", url, 422, json={"spec": {**old["spec"], "volumeMount": "/mydir"}}
    )
    assert (await call(a, "GET", url))["spec"]["volumeMount"] == "/workspace"
    run = await call(a, "PUT", url + "/start", 202)
    await reconcile(2)
    assert worker()["status"]["phase"] == "Ready"
    await call(a, "DELETE", url, 202, headers=delete_headers(run))
    await reconcile(2)
    await call(a, "GET", url, 404)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "persistent, target", [(False, True), (True, True), (True, False)]
)
async def test_unmanaged_volume_replacement(platform, monkeypatch, persistent, target):
    a, _, old, url, reconcile, worker = await unmanaged(
        platform, monkeypatch, persistent=persistent
    )
    new_volume = (
        {
            "persistentTemplate": {
                "name": "replacement",
                "spec": {"type": "cephfs-nfs"},
                "releaseWithInstance": False,
            }
        }
        if target
        else {"ephemeral": {"capacity": "2Gi"}}
    )

    async def claims():
        return {v["id"]: v["name"] for v in (await call(a, "GET", VOLUMES))["items"]}

    before = await claims()
    original_worker = deepcopy(worker())
    await call(a, "PUT", url, 422, json={"spec": {**old["spec"], "volume": new_volume}})
    assert await claims() == before
    assert worker() == original_worker
    assert (await call(a, "GET", url))["spec"] == old["spec"]

    # The original mount and unrelated edits still work after the refusal.
    image = "registry.example/test:2"
    await call(a, "PUT", url, json={"spec": {**old["spec"], "image": image}})
    run = await call(a, "PUT", url + "/start", 202)
    await reconcile(3)
    assert (await call(a, "GET", url))["status"]["phase"] == "Ready"
    assert worker()["spec"]["image"] == image
    assert worker()["spec"]["volume"] == original_worker["spec"]["volume"]
    await call(a, "DELETE", url, 202, headers=delete_headers(run))
    await reconcile(3)
    await call(a, "GET", url, 404)
    assert await claims() == before


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change, expected",
    [
        ({"volume": {"ephemeral": {"capacity": "3Gi"}}}, 422),
        ({"volume": {"ephemeral": {"capacity": "2048Mi"}}}, 200),
        ({"image": "registry.example/test:2"}, 200),
        ({"volumeMount": "/mydir"}, 200),
    ],
    ids=["resize", "equivalent", "image", "mount"],
)
async def test_stopped_ephemeral_capacity(platform, monkeypatch, change, expected):
    client, _, old, url, reconcile, worker = await unmanaged(platform, monkeypatch)
    spec = {**old["spec"], **change}
    await call(client, "PUT", url, expected, json={"spec": spec})
    # Rejected and equivalent quantities both leave the original units intact.
    stored = (await call(client, "GET", url))["spec"]
    assert stored == {**spec, "volume": old["spec"]["volume"]}

    run = await call(client, "PUT", url + "/start", 202)
    await reconcile(3)
    assert (await call(client, "GET", url))["status"]["phase"] == "Ready"
    assert worker()["spec"]["volume"] == {"ephemeral": {"capacity": "2Gi"}}
    assert worker()["spec"]["volumeMount"] == spec["volumeMount"]
    assert worker()["spec"]["image"] == spec["image"]
    await call(client, "DELETE", url, 202, headers=delete_headers(run))
    await reconcile(3)
    await call(client, "GET", url, 404)
