"""Opt-in personal storage. The binding is the durable allocation job."""

import asyncio
import logging
import os
import stat
from dataclasses import dataclass
from pathlib import Path
from time import time
from typing import Optional
from uuid import UUID, uuid4

from kubernetes.utils.quantity import parse_quantity
from pydantic import BaseModel, ConfigDict, ValidationError

from gpustack.api.tenant import personal_cluster_ids
from gpustack.gpu_instances.cluster_apis import ClusterOps
from gpustack.gpu_instances.cluster_apis_util import (
    get_namespace_name,
    get_persistent_volume_type_name,
    spec_persistent_volume,
    spec_persistent_volume_type,
)
from gpustack.gpu_instances.personal_volumes import _users, lock_candidate, preview
from gpustack.schemas.clusters import Cluster, is_gpu_service_cluster
from gpustack.schemas.gpu_instance_persistent_volume_types import (
    GPUInstancePersistentVolumeType as Storage,
)
from gpustack.schemas.gpu_instance_persistent_volumes import (
    GPUInstancePersistentVolume as Volume,
    GPUInstancePersistentVolumeSpec as Spec,
    GPUInstancePersistentVolumeStatus as Status,
    GPUInstancePersistentVolumeStoredStatus as StoredStatus,
    PersonalVolumeBinding as Binding,
)
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.server.db import async_session
from gpustack.utils.path_security import resolve_safe_path

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Policy:
    cluster_id: int
    type_id: int
    limit: int
    directory: Path
    request_dir: Optional[Path] = None


def configured():
    # A partial configuration must never opt back into user-selected storage.
    prefix = "GPUSTACK_PERSONAL_WORK_"
    if not any(key.startswith(prefix) for key in os.environ):
        return None
    request_dir = os.getenv(prefix + "REQUEST_DIR")
    policy = Policy(
        int(os.getenv(prefix + "CLUSTER_ID", "0")),
        int(os.getenv(prefix + "TYPE_ID", "0")),
        int(os.getenv(prefix + "LIMIT_BYTES", "300000000000")),
        Path(os.getenv(prefix + "EVIDENCE_DIR", "")),
        Path(request_dir) if request_dir is not None else None,
    )
    if (
        min(policy.cluster_id, policy.type_id, policy.limit) < 1
        or not policy.directory.is_absolute()
        or policy.limit >= 2**53
    ):
        raise ValueError("Invalid personal workspace configuration")
    if policy.request_dir is not None:
        requests = resolve_safe_path(policy.request_dir)
        evidence = resolve_safe_path(policy.directory)
        if (
            requests != policy.request_dir
            or requests.is_relative_to(evidence)
            or evidence.is_relative_to(requests)
        ):
            raise ValueError("Use a separate absolute quota request directory")
    return policy


class Choice(BaseModel):
    """Administrator's confirmation of an existing, inspected claim."""

    model_config = ConfigDict(extra="forbid", strict=True)
    cluster_id: int
    owner_principal_id: int
    volume_id: int
    volume_name: str
    volume_type_id: int
    pvc_uid: str

    @staticmethod
    def _trusted(info):
        return info.st_uid in (0, os.geteuid()) and not info.st_mode & 0o022

    @classmethod
    def load(cls, path):
        # Check the descriptors actually read, including after atomic replacement.
        flags = os.O_RDONLY | os.O_NOFOLLOW
        try:
            folder = os.open(path.parent, flags | os.O_DIRECTORY)
            try:
                if not cls._trusted(os.fstat(folder)):
                    return None
                fd = os.open(path.name, flags | os.O_NONBLOCK, dir_fd=folder)
                try:
                    info = os.fstat(fd)
                    if not cls._trusted(info) or not stat.S_ISREG(info.st_mode):
                        return None
                    data = os.read(fd, 4097)
                    if len(data) > 4096 or len(data) != info.st_size:
                        return None
                    return cls.model_validate_json(data)
                finally:
                    os.close(fd)
            finally:
                os.close(folder)
        except (OSError, ValidationError):
            return None

    def matches(self, policy, pv, uid):
        return (
            self.cluster_id == policy.cluster_id
            and self.owner_principal_id == pv.owner_principal_id
            and self.volume_id == pv.id
            and self.volume_name == pv.name
            and self.volume_type_id == policy.type_id == pv.persistent_volume_type_id
            and bool(uid)
            and self.pvc_uid == uid
        )


class QuotaRequest(Choice):
    """An enrollment request for the storage administrator, never launch evidence."""

    limit_bytes: int
    nfs_server: str
    nfs_share: str
    nfs_subdirectory: str
    requested_at: int

    def publish(self, directory: Path) -> None:
        name = f"{self.cluster_id}-{self.owner_principal_id}-{self.volume_id}.json"
        data = self.model_dump_json().encode()
        if len(data) > 4096 or resolve_safe_path(directory) != directory:
            raise ValueError("Invalid quota request or directory")
        folder = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            if not self._trusted(os.fstat(folder)):
                raise ValueError("Untrusted quota request directory")
            tmp = f".{uuid4().hex}.tmp"
            fd = os.open(
                tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o640, dir_fd=folder
            )
            try:
                with os.fdopen(fd, "wb") as out:
                    out.write(data)
                    out.flush()
                    os.fsync(out.fileno())
                try:
                    os.link(tmp, name, src_dir_fd=folder, dst_dir_fd=folder)
                except FileExistsError:
                    # Recovery after the publish succeeded but the SQL commit failed.
                    prior = self.load(directory / name)
                    if (
                        not prior
                        or not 0 < prior.requested_at <= self.requested_at
                        or prior
                        != self.model_copy(update={"requested_at": prior.requested_at})
                    ):
                        raise ValueError("Conflicting quota request") from None
            finally:
                os.unlink(tmp, dir_fd=folder)
            os.fsync(folder)
        finally:
            os.close(folder)


async def reserve_on_signup(session, user):
    policy = configured()
    if (
        policy
        and user.is_active
        and user.kind == PrincipalType.USER
        and not user.deleted_at
    ):
        if policy.cluster_id in await personal_cluster_ids(session, user.id):
            session.add(
                Binding(owner_principal_id=user.id, cluster_id=policy.cluster_id)
            )


async def storage_for(session, policy):
    cluster = await session.get(Cluster, policy.cluster_id)
    storage = await session.get(Storage, policy.type_id)
    if (
        not cluster
        or cluster.deleted_at
        or not is_gpu_service_cluster(cluster)
        or not storage
        or storage.deleted_at
        or storage.is_deleting()
        or cluster.owner_principal_id != storage.owner_principal_id
        or not storage.spec.nfs
        or storage.spec.s3
    ):
        raise ValueError("Storage unavailable")
    return cluster, storage


async def _claim_spec(ops, pv, storage, create):
    if pv.spec.type_ != storage.name or pv.persistent_volume_type_id != storage.id:
        return None
    owner = f"user-{pv.owner_principal_id}"
    name = get_persistent_volume_type_name(storage.name, owner)
    spec = spec_persistent_volume_type(storage, owner)
    if create:
        actual = await ops.create_persistent_volume_type(name=name, spec=spec)
    else:
        actual = await ops.read_persistent_volume_type(name)
    # Worker exposes a cluster-scoped StorageClass and a namespaced PVC.
    type_meta = (actual or {}).get("metadata", {})
    nfs = (actual or {}).get("spec", {}).get("nfs") or {}
    if (
        type_meta.get("name") != name
        or type_meta.get("namespace")
        or type_meta.get("deletionTimestamp")
        or any(
            nfs.get(k) != spec["nfs"].get(k)
            for k in ("server", "share", "subDirectory")
        )
    ):
        return None
    return {
        **spec_persistent_volume(pv),
        "type": name,
        "accessMode": "ReadWriteMany",
    }


async def inspect_claim(ops, pv, storage, create=False):
    """Read through the worker API. Only a new pending job may create a claim."""
    spec = await _claim_spec(ops, pv, storage, create)
    if not spec:
        return None
    if create:
        await ops.create_persistent_volume(name=pv.name, spec=spec)
    claim = await ops.read_persistent_volume(pv.name) or {}
    meta = claim.get("metadata", {})
    if (
        meta.get("name") == pv.name
        and meta.get("namespace") == get_namespace_name(f"user-{pv.owner_principal_id}")
        and not meta.get("deletionTimestamp")
        and claim.get("spec", {}).get("type") == spec["type"]
        and claim.get("status", {}).get("phase") == "Available"
        and meta.get("uid")
    ):
        return claim
    return None


def client(port, cluster, owner):
    return ClusterOps(port, cluster.id, cluster.registration_token, f"user-{owner}")


async def _allocate(session, owner, policy, storage):
    """Commit a unique intent before issuing any worker writes."""
    cid = policy.cluster_id
    slot = await session.get(Binding, (owner, cid), with_for_update=True)
    if slot and slot.persistent_volume_id:
        pv = await session.get(Volume, slot.persistent_volume_id)
        if (
            pv
            and pv.owner_principal_id == owner
            and pv.status
            and pv.status.phase == "Pending"
        ):
            return pv, None
        return None, None
    inventory = await preview(session, owner, cid)
    if inventory["status"] == "conflict":
        return None, None
    if inventory["volumes"]:
        choice = Choice.load(policy.directory / f"choice-{cid}-{owner}.json")
        if not choice:
            return None, None
        chosen = next(
            (v for v in inventory["volumes"] if v["id"] == choice.volume_id), None
        )
        if not chosen or any(m["release_with_instance"] for m in chosen["mounts"]):
            return None, None
        pv = await session.get(Volume, choice.volume_id)
        if not pv or not choice.matches(policy, pv, choice.pvc_uid):
            return None, None
        return pv, choice

    if not slot:
        slot = Binding(owner_principal_id=owner, cluster_id=cid)
        session.add(slot)
        await session.flush()
    pv = await Volume.create(
        session,
        Volume(
            name=f"kb310-c{cid}-u{owner}",
            owner_principal_id=owner,
            creator_id=owner,
            persistent_volume_type_id=storage.id,
            spec=Spec(type_=storage.name, capacity=str(policy.limit)),
            status=StoredStatus(
                phase="Pending",
                quota_cluster_id=cid if policy.request_dir else None,
            ),
        ),
        auto_commit=False,
    )
    slot.persistent_volume_id = pv.id
    await session.commit()
    return pv, None


def _quota_uid(claim, pv, policy):
    """Check the worker identity both on strict creation and on the bound claim."""
    meta = claim.get("metadata") or {}
    spec = claim.get("spec") or {}
    uid = meta.get("uid")
    owner = f"user-{pv.owner_principal_id}"
    if (
        meta.get("name") != pv.name
        or meta.get("namespace") != get_namespace_name(owner)
        or meta.get("deletionTimestamp")
        or not isinstance(uid, str)
        or not UUID(uid).int
        or str(UUID(uid)) != uid
        or spec.get("type") != get_persistent_volume_type_name(pv.spec.type_, owner)
        or spec.get("accessMode") != "ReadWriteMany"
        or parse_quantity(spec.get("capacity")) != policy.limit
    ):
        raise ValueError("Unexpected personal claim")
    return uid


async def _request_quota(session, ops, owner, policy, pv, storage):
    status = pv.status
    if (
        not policy.request_dir
        or not isinstance(status, StoredStatus)
        or status.quota_cluster_id != policy.cluster_id
        or pv.name != f"kb310-c{policy.cluster_id}-u{owner}"
        or pv.creator_id != owner
        or pv.owner_principal_id != owner
        or pv.spec.capacity != str(policy.limit)
    ):
        return False
    if not status.quota_pvc_uid:
        spec = await _claim_spec(ops, pv, storage, True)
        if not spec:
            return False
        # A conflicting claim or lost create response needs manual inspection.
        created = await ops.create_persistent_volume(
            name=pv.name, spec=spec, ignore_existed=False
        )
        uid = _quota_uid(created, pv, policy)
        status = status.model_copy(update={"quota_pvc_uid": uid})
        await pv.update(session, {"status": status})

    claim = await inspect_claim(ops, pv, storage)
    if not claim:
        return False
    uid = _quota_uid(claim, pv, policy)
    bound = claim["status"].get("volume") or {}
    if uid != status.quota_pvc_uid or bound.get("name") != f"pvc-{uid}":
        return False
    # Both allocation and UID recording commit before the worker read.
    slot = await session.get(
        Binding,
        (owner, policy.cluster_id),
        populate_existing=True,
        with_for_update=True,
    )
    if not slot or slot.persistent_volume_id != pv.id:
        return False
    nfs = spec_persistent_volume_type(storage, f"user-{owner}")["nfs"]
    request = QuotaRequest(
        cluster_id=policy.cluster_id,
        owner_principal_id=owner,
        volume_id=pv.id,
        volume_name=pv.name,
        volume_type_id=policy.type_id,
        pvc_uid=uid,
        limit_bytes=policy.limit,
        nfs_server=nfs["server"],
        nfs_share=nfs["share"],
        nfs_subdirectory=nfs["subDirectory"],
        requested_at=int(time()),
    )
    request.publish(policy.request_dir)
    return True


async def provision(session, owner, policy, port):
    if (await session.scalar(_users().where(Principal.id == owner))) is None:
        return
    if policy.cluster_id not in await personal_cluster_ids(session, owner):
        return
    cluster, storage = await storage_for(session, policy)
    pv, choice = await _allocate(session, owner, policy, storage)
    if not pv or pv.deleted_at or pv.is_deleting():
        return
    async with client(port, cluster, owner) as ops:
        if not choice and (
            policy.request_dir or getattr(pv.status, "quota_cluster_id", None)
        ):
            if await _request_quota(session, ops, owner, policy, pv, storage):
                await pv.update(session, {"status": Status(phase="Ready")})
            return
        claim = await inspect_claim(ops, pv, storage, create=choice is None)
    if not claim:
        return
    if choice:
        pv = await lock_candidate(session, owner, pv.id)
        if not pv or not choice.matches(policy, pv, claim["metadata"]["uid"]):
            return
        key = (owner, policy.cluster_id)
        slot = await session.get(Binding, key, with_for_update=True)
        if not slot:
            slot = Binding(owner_principal_id=owner, cluster_id=policy.cluster_id)
            session.add(slot)
        if not slot.persistent_volume_id:
            slot.persistent_volume_id = pv.id
        await session.commit()
    else:
        await pv.update(session, {"status": Status(phase="Ready")})


class WorkspaceController:
    """Leader-only backfill and retry loop for active personal accounts."""

    def __init__(self, config):
        self.port = config.get_api_port()

    async def start(self):
        policy = configured()
        while policy:
            async with async_session() as session:
                owners = (await session.exec(_users().order_by(Principal.id))).all()
            for owner in owners:
                try:
                    async with async_session() as session:
                        await asyncio.wait_for(
                            provision(session, owner, policy, self.port), 15
                        )
                except Exception as exc:
                    logger.warning(
                        "Workspace provisioning for %d deferred (%s)",
                        owner,
                        type(exc).__name__,
                    )
            await asyncio.sleep(30)
