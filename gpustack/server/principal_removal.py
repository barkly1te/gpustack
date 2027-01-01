"""Shared admission checks for principal removal."""

from dataclasses import dataclass
from typing import Any, List, Tuple

from sqlalchemy import and_, exists, func, or_
from sqlalchemy.orm import aliased
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import ConflictException
from gpustack.schemas.api_keys import ApiKey
from gpustack.schemas.benchmark import Benchmark
from gpustack.schemas.cache_services import CacheService
from gpustack.schemas.clusters import CloudCredential, Cluster, WorkerPool
from gpustack.schemas.custom_recipes import CustomRecipe
from gpustack.schemas.gpu_instance_persistent_volume_types import (
    GPUInstancePersistentVolumeType,
)
from gpustack.schemas.gpu_instance_persistent_volumes import (
    GPUInstancePersistentVolume,
    PersonalVolumeBinding,
)
from gpustack.schemas.gpu_instance_ssh_public_keys import GPUInstanceSSHPublicKey
from gpustack.schemas.gpu_instance_templates import GPUInstanceTemplate
from gpustack.schemas.gpu_instances import GPUInstance
from gpustack.schemas.inference_backend import InferenceBackend
from gpustack.schemas.model_files import ModelFile
from gpustack.schemas.model_provider import ModelProvider
from gpustack.schemas.model_routes import ModelRoute
from gpustack.schemas.models import Model, ModelInstance
from gpustack.schemas.principals import (
    OrgRole,
    Principal,
    PrincipalMembership,
    PrincipalType,
)
from gpustack.schemas.workers import Worker


@dataclass(frozen=True)
class RemovalBlocker:
    """A resource family that prevents irreversible principal deletion."""

    resource_type: str
    count: int = 1

    def as_dict(self) -> dict:
        return {"resource_type": self.resource_type, "count": self.count}

    def message(self) -> str:
        noun = "resource" if self.count == 1 else "resources"
        return f"{self.count} {self.resource_type} {noun}"


# Active rows are blockers. GPU lifecycle rows are retained while their
# downstream cleanup is pending, so those families include soft-deleted rows.
_ACTIVE_RESOURCE_SPECS: Tuple[Tuple[Any, str], ...] = (
    (ApiKey, "api_keys"),
    (Model, "models"),
    (ModelInstance, "model_instances"),
    (ModelRoute, "model_routes"),
    (Cluster, "clusters"),
    (WorkerPool, "worker_pools"),
    (CloudCredential, "cloud_credentials"),
    (Benchmark, "benchmarks"),
    (InferenceBackend, "inference_backends"),
    (ModelFile, "model_files"),
    (ModelProvider, "model_providers"),
    (CacheService, "cache_services"),
    (CustomRecipe, "custom_recipes"),
    (Worker, "workers"),
)

_PENDING_RESOURCE_SPECS: Tuple[Tuple[Any, str], ...] = (
    (GPUInstance, "gpu_instances"),
    (GPUInstancePersistentVolume, "persistent_volumes"),
    (GPUInstancePersistentVolumeType, "persistent_volume_types"),
    (GPUInstanceSSHPublicKey, "ssh_public_keys"),
    (GPUInstanceTemplate, "gpu_instance_templates"),
    (PersonalVolumeBinding, "personal_volume_bindings"),
)


async def _count_resources(
    session: AsyncSession,
    model: Any,
    owner_principal_id: int,
    *,
    include_deleted: bool,
) -> int:
    conditions = [model.owner_principal_id == owner_principal_id]
    if not include_deleted and hasattr(model, "deleted_at"):
        conditions.append(model.deleted_at.is_(None))
    statement = select(func.count()).select_from(model).where(*conditions)
    result = await session.scalar(statement)
    return int(result or 0)


async def has_other_effective_owner(
    session: AsyncSession,
    org_principal_id: int,
    exclude_member_principal_id: int,
) -> bool:
    """Return whether another active user or group can own an Org."""
    group_membership = aliased(PrincipalMembership)
    statement = (
        select(PrincipalMembership.id)
        .join(Principal, Principal.id == PrincipalMembership.member_principal_id)
        .where(
            PrincipalMembership.parent_principal_id == org_principal_id,
            PrincipalMembership.role == OrgRole.OWNER,
            PrincipalMembership.member_principal_id != exclude_member_principal_id,
            PrincipalMembership.deleted_at.is_(None),
            Principal.deleted_at.is_(None),
            or_(
                Principal.kind == PrincipalType.USER,
                and_(
                    Principal.kind == PrincipalType.GROUP,
                    exists(
                        select(group_membership.id).where(
                            group_membership.parent_principal_id == Principal.id,
                            group_membership.deleted_at.is_(None),
                        )
                    ),
                ),
            ),
        )
        .limit(1)
    )
    return (await session.exec(statement)).first() is not None


async def collect_principal_blockers(
    session: AsyncSession,
    principal_id: int,
    principal_kind: PrincipalType,
) -> List[RemovalBlocker]:
    """Collect database resources that must be handled before deletion."""
    blockers: List[RemovalBlocker] = []

    for model, label in _ACTIVE_RESOURCE_SPECS:
        if principal_kind == PrincipalType.USER and label == "api_keys":
            continue
        count = await _count_resources(
            session,
            model,
            principal_id,
            include_deleted=False,
        )
        if count:
            blockers.append(RemovalBlocker(label, count))

    for model, label in _PENDING_RESOURCE_SPECS:
        count = await _count_resources(
            session,
            model,
            principal_id,
            include_deleted=True,
        )
        if count:
            blockers.append(RemovalBlocker(label, count))

    if principal_kind == PrincipalType.USER:
        owner_org_ids = (
            await session.exec(
                select(PrincipalMembership.parent_principal_id)
                .join(
                    Principal,
                    Principal.id == PrincipalMembership.parent_principal_id,
                )
                .where(
                    PrincipalMembership.member_principal_id == principal_id,
                    PrincipalMembership.role == OrgRole.OWNER,
                    PrincipalMembership.deleted_at.is_(None),
                    Principal.kind == PrincipalType.ORG,
                    Principal.deleted_at.is_(None),
                )
            )
        ).all()
        unprotected_org_ids = [
            org_id
            for org_id in owner_org_ids
            if not await has_other_effective_owner(session, org_id, principal_id)
        ]
        if unprotected_org_ids:
            blockers.append(
                RemovalBlocker("organization_ownerships", len(unprotected_org_ids))
            )

    if principal_kind == PrincipalType.ORG:
        group_membership_statement = (
            select(PrincipalMembership.id)
            .join(Principal, Principal.id == PrincipalMembership.member_principal_id)
            .where(
                PrincipalMembership.parent_principal_id == principal_id,
                PrincipalMembership.deleted_at.is_(None),
                Principal.kind == PrincipalType.GROUP,
                Principal.deleted_at.is_(None),
            )
            .limit(1)
        )
        if (await session.exec(group_membership_statement)).first() is not None:
            blockers.append(RemovalBlocker("user_groups", 1))

    return blockers


async def ensure_principal_removable(
    session: AsyncSession,
    principal_id: int,
    principal_kind: PrincipalType,
) -> None:
    """Raise a conflict when irreversible deletion has active blockers."""
    blockers = await collect_principal_blockers(session, principal_id, principal_kind)
    if not blockers:
        return
    labels = [blocker.resource_type for blocker in blockers]
    raise ConflictException(
        message=(
            "Principal still owns resources: "
            f"{', '.join(labels)}. Remove them before deleting."
        ),
        details={"blockers": [blocker.as_dict() for blocker in blockers]},
    )
