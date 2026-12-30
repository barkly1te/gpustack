"""Inspect personal workspace candidates with a read-only database account.

Run python -m gpustack.gpu_instances.personal_volumes --cluster-id ID
with GPUSTACK_DATABASE_URL set. Optionally restrict to --owner-principal-id ID.
The JSON lines describe database references only. A detached volume has no
intrinsic cluster, so its storage location still needs manual verification.
"""

import argparse
import asyncio
import json
import os
from typing import Optional

from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.tenant import TenantContext
from gpustack.schemas.clusters import Cluster
from gpustack.schemas.gpu_instance_persistent_volumes import (
    GPUInstancePersistentVolume as Volume,
    PersonalVolumeBinding as Binding,
)
from gpustack.schemas.gpu_instances import GPUInstance as Instance
from gpustack.schemas.principals import Principal, PrincipalType


def _users():
    return select(Principal.id).where(
        Principal.kind == PrincipalType.USER,
        Principal.deleted_at.is_(None),
        Principal.is_active.is_(True),
    )


async def _inventory(session: AsyncSession, owner: int, cluster_id: int) -> tuple:
    # Detect references from another owner without reading their instance details.
    foreign_mount = (
        select(Instance.id)
        .where(
            Instance.persistent_volume_id == Volume.id,
            Instance.owner_principal_id != owner,
        )
        .exists()
    )
    rows = await session.exec(
        select(Volume, foreign_mount)
        .where(Volume.owner_principal_id == owner)
        .order_by(Volume.id)
    )
    volumes = {}
    for volume, foreign in rows:
        volumes[volume.id] = dict(
            id=volume.id,
            name=volume.name,
            capacity=volume.spec.capacity,
            clusters=set(),
            mounts=[],
            conflicts=[],
        )
        if foreign:
            volumes[volume.id]["conflicts"].append("foreign_attachment")
        if volume.deleted_at or volume.is_deleting():
            volumes[volume.id]["conflicts"].append("deleting")

    names = {v["name"]: v for v in volumes.values()}
    conflicts = []
    instances = await session.exec(
        select(
            Instance.id,
            Instance.cluster_id,
            Instance.persistent_volume_id,
            Instance.spec,
        )
        .where(Instance.owner_principal_id == owner)
        .order_by(Instance.id)
    )
    for instance in instances:
        spec = instance.spec.volume
        template = spec and spec.persistent_template
        ref = spec and (spec.persistent or template)
        if not ref and instance.persistent_volume_id is None:
            continue
        entry = volumes.get(instance.persistent_volume_id)
        named = names.get(ref.name) if ref else None
        if not entry or entry is not named:
            if instance.cluster_id == cluster_id:
                conflicts.append(instance.id)
            # Both the FK and the name used by the controller may point to data.
            for affected in (entry, named):
                if affected:
                    affected["clusters"].add(instance.cluster_id)
                    affected["conflicts"].append("inconsistent_reference")
            continue
        entry["clusters"].add(instance.cluster_id)
        entry["mounts"].append(
            dict(
                instance_id=instance.id,
                cluster_id=instance.cluster_id,
                path=instance.spec.volume_mount,
                release_with_instance=bool(template and template.release_with_instance),
            )
        )
    return volumes, conflicts


async def preview(
    session: AsyncSession, owner_principal_id: int, cluster_id: int
) -> dict:
    """Read one account for an offline audit. Never expose caller-supplied IDs via HTTP."""
    owner = owner_principal_id
    with session.no_autoflush:
        if await session.scalar(_users().where(Principal.id == owner)) is None:
            raise ValueError("Active personal account required")
        cluster = select(Cluster.id).where(
            Cluster.id == cluster_id, Cluster.deleted_at.is_(None)
        )
        if await session.scalar(cluster) is None:
            raise ValueError("Unknown cluster")
        volumes, conflicts = await _inventory(session, owner, cluster_id)
        bindings = await session.exec(
            select(Binding.cluster_id, Binding.persistent_volume_id).where(
                Binding.owner_principal_id == owner
            )
        )
    bound = dict(bindings.all())
    candidates = []
    for vid, volume in volumes.items():
        clusters = volume.pop("clusters")
        clusters.update(cid for cid, value in bound.items() if value == vid)
        if clusters and cluster_id not in clusters:
            continue
        if len(clusters) > 1:
            volume["conflicts"].append("multiple_clusters")
        volume["cluster_known"] = bool(clusters)
        candidates.append(volume)

    status = ("none", "single", "multiple")[min(len(candidates), 2)]
    if conflicts or any(v["conflicts"] for v in candidates):
        status = "conflict"
    return dict(
        owner_principal_id=owner,
        cluster_id=cluster_id,
        status=status,
        reserved=cluster_id in bound,
        bound_volume_id=bound.get(cluster_id),
        conflicting_instance_ids=conflicts,
        volumes=candidates,
    )


async def lock_candidate(
    session: AsyncSession, owner: int, volume_id: int
) -> Optional[Volume]:
    """Recheck the row under the same lock used to start deletion."""
    pv = await session.get(
        Volume, volume_id, with_for_update=True, populate_existing=True
    )
    if not pv or pv.owner_principal_id != owner or pv.deleted_at or pv.is_deleting():
        return None
    return pv


async def register(
    session: AsyncSession, ctx: TenantContext, cluster_id: int, volume_id: Optional[int]
) -> None:
    """Reserve an empty workspace or record an explicit choice in the caller's transaction.

    Registration does not change release-with-instance flags.
    On IntegrityError roll back and re-read the competing reservation.
    """
    owner = ctx.user.id
    if (
        not ctx.current_is_personal_scope
        or ctx.current_principal_id != owner
        or cluster_id not in ctx.accessible_cluster_ids
    ):
        raise ValueError("Personal scope and cluster access required")
    if (
        await session.scalar(_users().where(Principal.id == owner).with_for_update())
        is None
    ):
        raise ValueError("Active personal account required")
    report = await preview(session, owner, cluster_id)
    allowed = {v["id"] for v in report["volumes"]} or {None}
    if report["status"] == "conflict" or volume_id not in allowed:
        raise ValueError("Invalid personal volume choice")
    if volume_id is not None and not await lock_candidate(session, owner, volume_id):
        raise ValueError("Volume no longer available")
    session.add(
        Binding(
            owner_principal_id=owner,
            cluster_id=cluster_id,
            persistent_volume_id=volume_id,
        )
    )
    await session.flush()


async def _main() -> None:
    from gpustack.server.init_db import init_db_engine

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cluster-id", required=True, type=int)
    parser.add_argument("--owner-principal-id", type=int)
    args = parser.parse_args()
    url = os.getenv("GPUSTACK_DATABASE_URL", "")
    if not url.startswith(("postgresql://", "mysql://")):
        parser.error("GPUSTACK_DATABASE_URL must start with postgresql:// or mysql://")
    engine = await init_db_engine(url)
    try:
        async with AsyncSession(engine) as session:
            owners = [args.owner_principal_id]
            if args.owner_principal_id is None:
                owners = await session.exec(_users().order_by(Principal.id))
            for owner in owners:
                report = await preview(session, owner, args.cluster_id)
                print(json.dumps(report, sort_keys=True))
    finally:
        await engine.dispose()


if __name__ == "__main__":
    try:
        asyncio.run(_main())
    except Exception as exc:
        # Driver errors may contain the connection URI or data from an invalid row.
        raise SystemExit(f"Preview failed ({type(exc).__name__})") from None
