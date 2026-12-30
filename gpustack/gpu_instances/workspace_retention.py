"""Guard the personal data lifecycle independently of instance lifetime."""

from sqlmodel import select

from gpustack.api.exceptions import ConflictException
from gpustack.gpu_instances.workspaces import Binding, Volume, configured
from gpustack.schemas.gpu_instances import GPUInstanceVolume
from gpustack.schemas.principals import Principal, PrincipalType


async def _personal(session, owner):
    kind = await session.scalar(select(Principal.kind).where(Principal.id == owner))
    return kind == PrincipalType.USER


async def managed_type(session, owner, type_id):
    policy = configured()
    return bool(
        policy and policy.type_id == type_id and await _personal(session, owner)
    )


async def protected(session, volume, *, lock=False):
    # Keep a confirmed choice safe even if the server restarts without its policy.
    query = select(Binding.cluster_id).where(Binding.persistent_volume_id == volume.id)
    # After waiting for the volume lock, use a current read even at MySQL's
    # REPEATABLE READ isolation. Finalizer probes don't need to hold this lock.
    if lock:
        query = query.with_for_update(read=True)
    binding = await session.scalar(query)
    return binding is not None or await managed_type(
        session, volume.owner_principal_id, volume.persistent_volume_type_id
    )


async def check_user_removal(session, owner):
    # Serialize account removal with registration before checking for a cascade.
    await session.scalar(
        select(Principal.id).where(Principal.id == owner).with_for_update()
    )
    reserved = await session.scalar(
        select(Binding.cluster_id)
        .where(Binding.owner_principal_id == owner)
        .limit(1)
        .with_for_update(read=True)
    )
    policy = configured()
    if reserved is not None or (
        policy
        and await session.scalar(
            select(Volume.id)
            .where(
                Volume.owner_principal_id == owner,
                Volume.persistent_volume_type_id == policy.type_id,
            )
            .limit(1)
            .with_for_update(read=True)
        )
    ):
        raise ConflictException(
            message="Review personal storage before account removal"
        )


async def check_cluster_removal(session, cluster_id):
    if (
        await session.scalar(
            select(Binding.owner_principal_id)
            .where(Binding.cluster_id == cluster_id)
            .limit(1)
        )
        is not None
    ):
        raise ConflictException(
            message="Review personal storage before cluster removal"
        )


async def legacy_release(session, instance):
    """A legacy template can still carry an opt-in destructive release."""
    volume = instance.spec.volume
    template = volume and volume.persistent_template
    if not template or not template.release_with_instance:
        return False
    policy = configured()
    if (
        policy
        and policy.cluster_id == instance.cluster_id
        and await _personal(session, instance.owner_principal_id)
    ):
        return True
    if instance.persistent_volume_id:
        return (
            await session.scalar(
                select(Binding.cluster_id).where(
                    Binding.persistent_volume_id == instance.persistent_volume_id
                )
            )
            is not None
        )
    return False


async def retaining_edit(session, ctx, instance, edit):
    """Let an owner drop a legacy template without changing the actual mount.

    This is the only storage edit allowed before adoption. The caller remains
    unable to start the instance until the selected claim is verified.
    """
    policy = configured()
    if (
        not policy
        or policy.cluster_id != instance.cluster_id
        or not ctx.current_is_personal_scope
        or instance.cluster_id not in ctx.accessible_cluster_ids
        or instance.owner_principal_id != ctx.user.id
        or not await legacy_release(session, instance)
        or not instance.persistent_volume_id
    ):
        return False

    name = instance.spec.volume.persistent_template.name
    ref = GPUInstanceVolume(persistent={"name": name})
    if edit != instance.spec.model_copy(update={"volume": ref}):
        return False
    pv = await session.get(Volume, instance.persistent_volume_id)
    return bool(pv and pv.name == name and pv.owner_principal_id == ctx.user.id)
