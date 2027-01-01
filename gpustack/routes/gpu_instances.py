"""GPU instance HTTP routes.

``status.phase`` is the source of truth; the controller reconciles it
against the worker-side ``Instance`` CR. State machine:

    None ──► Pending ──► NotReady ──► Ready
                                       │
                              /stop ───┤
                                       ▼
            Stopping ─(operator reports phase=Stopped)─► Stopped
                                                          │
                                                    /start│
                                                          ▼
                                                       Starting
                                                          │
                                          ────────────────┘
                                          ▼ (re-enters Pending → … → Ready)

    *Failed (initial-create failures; terminal until):
        - /delete ─► Deleting (cleanup)

    /delete works from **any** phase and is sticky: the controller's
    ``_write_status`` refuses to overwrite a row that already reads
    Deleting, so an in-flight Stopping/Starting reconcile cannot
    resurrect it.

Route → target phase:
    DELETE /{id}        → Deleting   (any phase)
    PUT    /{id}/stop   → Stopping   (rejected from in-flight / terminal phases)
    PUT    /{id}/start  → Starting   (only from Stopped)
"""

from contextlib import asynccontextmanager
from decimal import DecimalException, Inexact, localcontext
from typing import Annotated, Dict, List, Optional, Tuple, Union
from uuid import uuid4

from fastapi import APIRouter, Body, Depends, Header, Request
from kubernetes.utils import parse_quantity
from sqlmodel import select
from starlette.responses import StreamingResponse

from gpustack.api.streaming import tenant_streaming
from gpustack.api.exceptions import (
    AlreadyExistsException,
    ConflictException,
    InternalServerErrorException,
    InvalidException,
    NotFoundException,
)
from gpustack.api.tenant import (
    bypass_tenant_filter,
    tenant_list_conditions,
    TenantContext,
    assert_cluster_visible,
    assert_org_owned_writable,
    validate_owner_principal,
)
from gpustack.gpu_instances import system_disk, validate_k8s_object_name
from gpustack.gpu_instances.workspace_gate import enforce
from gpustack.gpu_instances.workspace_retention import (
    legacy_release,
    managed_type,
    retaining_edit,
)
from gpustack.gpu_instances.cluster_apis import ClusterOps
from gpustack.gpu_instances.cluster_apis_util import principal_namespace_identifier
from gpustack.gpu_instances import resources as resource_api
from gpustack.gpu_instances.placeholders import substitute_generated_placeholders
from gpustack.routes.gpu_instance_persistent_volumes import resolve_pv_type_for_ctx
from gpustack.routes.gpu_instances_helper import (
    assert_cluster_gpu_service,
    display_name_label,
    order_by_display_label,
)
from gpustack.schemas.clusters import Cluster

from gpustack.schemas import (
    GPUInstance,
    GPUInstancePersistentVolume,
    GPUInstanceType,
    GPUInstanceUpdate,
    GPUInstancePublic,
    GPUInstanceListParams,
    GPUInstancesPublic,
    GPUInstanceCreate,
)
from gpustack.schemas.gpu_instances import (
    FAILED_PHASES,
    INTERRUPTED_PHASES,
    TRANSITIONING_PHASES,
    GPUInstancePhase,
    GPUInstanceResources,
    GPUInstanceSpec,
    GPUInstanceStatus,
    GPUInstanceVolume,
)
from gpustack.schemas.gpu_instance_types import GPUInstanceTypePublic
from gpustack.schemas.principals import Principal, platform_principal_id
from gpustack.server.bus import EventType
from gpustack.server.db import async_session
from gpustack.server.deps import SessionDep, TenantContextDep, require_expected_actor
from sqlmodel.ext.asyncio.session import AsyncSession

router = APIRouter()


@router.get("", response_model=GPUInstancesPublic)
async def get_gpu_instances(
    ctx: TenantContextDep,
    params: GPUInstanceListParams = Depends(),
    search: Optional[str] = None,
):
    owner_principal_id = ctx.current_principal_id or platform_principal_id()
    if bypass_tenant_filter(ctx):
        owner_principal_id = None

    fields: dict = {}
    if owner_principal_id is not None:
        fields["owner_principal_id"] = owner_principal_id

    fuzzy_fields: dict = {}
    if search:
        # The Name column renders ``display_name || name``, so searching only
        # ``name`` hid rows behind the label the list actually shows (#6104).
        fuzzy_fields["name"] = search
        fuzzy_fields["display_name"] = search

    if params.watch:
        return StreamingResponse(
            tenant_streaming(
                GPUInstance,
                ctx,
                fields=fields,
                fuzzy_fields=fuzzy_fields,
                event_transform=_inject_type_snapshot_detail_into_event,
                send_delete_for_previously_delivered=True,
            ),
            media_type="text/event-stream",
        )

    async with async_session() as session:
        paginated = await GPUInstance.paginated_by_query(
            session=session,
            fields=fields,
            extra_conditions=tenant_list_conditions(ctx, GPUInstance),
            fuzzy_fields=fuzzy_fields,
            order_by=order_by_display_label(
                params.order_by, display_name_label(GPUInstance)
            ),
            page=params.page,
            per_page=params.perPage,
        )
        type_rows = await _types_by_snapshot(session, paginated.items)
        return GPUInstancesPublic(
            items=[
                _public_with_type_rows(instance, type_rows)
                for instance in paginated.items
            ],
            pagination=paginated.pagination,
        )


@router.get("/{id}", response_model=GPUInstancePublic)
async def get_gpu_instance(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
):
    return await _to_public_with_type(
        session,
        ensure_visible(
            await GPUInstance.one_by_id(
                session=session,
                id=id,
            ),
            ctx,
        ),
    )


@router.post(
    "", response_model=GPUInstancePublic, dependencies=[Depends(require_expected_actor)]
)
async def create_gpu_instance(
    session: SessionDep,
    ctx: TenantContextDep,
    create_obj: GPUInstanceCreate,
    expected_disk: Annotated[
        Optional[List[str]], Header(alias="X-Expected-System-Disk")
    ] = None,
):
    if create_obj.cluster_id is None:
        raise InvalidException(message="cluster_id is required")

    if create_obj.owner_principal_id is None:
        create_obj.owner_principal_id = (
            ctx.current_principal_id or platform_principal_id()
        )
    validate_owner_principal(
        create_obj.owner_principal_id,
        ctx,
        resource_label="GPU instance",
        allow_member=True,
    )

    # A GPU instance is a workload, not org-owned infrastructure: it may run
    # on any cluster the caller can see — one owned by the instance's Org, or
    # one shared via cluster_access (e.g. the Default-Org cluster granted to
    # every authenticated user for usage). Cluster ownership is the model-level
    # rule; a workload only requires visibility. A cluster the caller can't see
    # is a 404, so cross-tenant cluster ids can't be probed or targeted.
    if create_obj.cluster_id is not None:
        not_found = f"Cluster {create_obj.cluster_id} not found"
        cluster = await Cluster.one_by_id(session, create_obj.cluster_id)
        assert_cluster_visible(ctx, cluster, not_found_message=not_found)
        if cluster.deleted_at is not None:
            raise NotFoundException(message=not_found)
        assert_cluster_gpu_service(cluster)

    persistent_volume_id, persistent_disk = await _validate_create_obj(
        session, ctx, create_obj, expected_disk
    )

    type_snapshot = await _resolve_type_snapshot(
        session,
        cluster_id=create_obj.cluster_id,
        type_name=create_obj.spec.type_,
        resources=create_obj.spec.resources,
    )

    existed = await GPUInstance.exist_by_fields(
        session=session,
        fields={
            "owner_principal_id": create_obj.owner_principal_id,
            "name": create_obj.name,
        },
    )
    if existed:
        raise AlreadyExistsException(
            message=(f"GPU instance with name '{create_obj.name}' already exists."),
        )

    source = _build_create_source(
        create_obj, ctx.user.id, persistent_volume_id, type_snapshot
    )
    if persistent_disk:
        source["system_disk_origin"] = source["run_id"] = uuid4().hex
    async with handle_error(
        message="Failed to create GPU instance",
    ):
        return await _to_public_with_type(
            session,
            await GPUInstance.create(
                session=session,
                source=source,
            ),
        )


@router.put(
    "/{id}",
    response_model=GPUInstancePublic,
    dependencies=[Depends(require_expected_actor)],
)
async def update_gpu_instance(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    update_obj: GPUInstanceUpdate,
):
    ret = ensure_writable(
        await GPUInstance.one_by_id(
            session=session,
            id=id,
            for_update=True,
            refresh=True,
        ),
        ctx,
    )

    spec = update_obj.spec
    if spec and (spec.resources != ret.spec.resources or spec.type_ != ret.spec.type_):
        await _workload_cluster(session, ctx, ret)
    source = await _build_update_source(session, ctx, update_obj, ret)
    if not source:
        return await _to_public_with_type(session, ret)

    async with handle_error(
        message="Failed to update GPU instance",
    ):
        await ret.update(
            session=session,
            source=source,
        )
        return await _to_public_with_type(session, ret)


@router.delete(
    "/{id}",
    status_code=202,
    response_model=GPUInstancePublic,
    dependencies=[Depends(require_expected_actor)],
)
async def delete_gpu_instance(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    if_match: Optional[List[str]] = Header(
        None,
        alias="If-Match",
        description="Required. Send exactly one double-quoted runId from the confirmation.",
    ),
):
    """Delete only the launch the caller confirmed.

    Invalid or missing If-Match returns 409 after authorization. Refresh and
    obtain a new confirmation before retrying.
    """
    return await _transition_to_phase(
        session,
        ctx,
        id,
        action="delete",
        expected_match=if_match,
        target_phase=GPUInstancePhase.DELETING,
        fail_message="Failed to delete GPU instance",
    )


@router.put(
    "/{id}/stop",
    status_code=202,
    response_model=GPUInstancePublic,
    dependencies=[Depends(require_expected_actor)],
)
async def stop_gpu_instance(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
    run_id: Optional[str] = Body(None, embed=True, alias="runId"),
):
    """Stop only the launch the caller confirmed."""
    return await _transition_to_phase(
        session,
        ctx,
        id,
        action="stop",
        expected_run=run_id,
        target_phase=GPUInstancePhase.STOPPING,
        fail_message="Failed to stop GPU instance",
    )


@router.put(
    "/{id}/start",
    status_code=202,
    response_model=GPUInstancePublic,
    dependencies=[Depends(require_expected_actor)],
)
async def start_gpu_instance(
    session: SessionDep,
    ctx: TenantContextDep,
    id: int,
):
    """Mark the instance for starting."""
    return await _transition_to_phase(
        session,
        ctx,
        id,
        action="start",
        target_phase=GPUInstancePhase.STARTING,
        fail_message="Failed to start GPU instance",
    )


async def _workload_cluster(
    session: AsyncSession, ctx: TenantContext, instance: GPUInstance
) -> Cluster:
    cluster = await Cluster.one_by_id(session, instance.cluster_id)
    assert_cluster_visible(ctx, cluster)
    if cluster.deleted_at:
        raise NotFoundException(message="Cluster not found")
    assert_cluster_gpu_service(cluster)
    return cluster


async def _workload_ops(
    request: Request, session: AsyncSession, ctx: TenantContext, instance: GPUInstance
) -> ClusterOps:
    cluster = await _workload_cluster(session, ctx, instance)
    principal = await Principal.one_by_id(session, instance.owner_principal_id)
    if not principal:
        raise NotFoundException(message="GPU instance unavailable")
    return ClusterOps(
        server_api_port=request.app.state.server_config.get_api_port(),
        cluster_id=cluster.id,
        cluster_registration_token=cluster.registration_token,
        cluster_owner_principal_identifier=principal_namespace_identifier(principal),
    )


@router.get("/{id}/resources", response_model=resource_api.ResourceReport)
async def get_instance_resources(
    request: Request, session: SessionDep, ctx: TenantContextDep, id: int
) -> resource_api.ResourceReport:
    instance = ensure_visible(await GPUInstance.one_by_id(session, id), ctx)
    async with await _workload_ops(request, session, ctx, instance) as ops:
        report = await resource_api.resource_report(ops, instance)
        return report.model_copy(update={"run_id": instance.run_id})


def ensure_visible(obj: GPUInstance, ctx: TenantContext) -> GPUInstance:
    if obj and is_visible(obj, ctx):
        return obj
    raise NotFoundException(message="GPU instance not found")


def ensure_writable(obj: GPUInstance, ctx: TenantContext) -> GPUInstance:
    if obj is None:
        raise NotFoundException(message="GPU instance not found")
    assert_org_owned_writable(
        ctx, obj, resource_label="GPU instance", allow_member=True
    )
    return obj


def is_visible(obj: GPUInstance, ctx: TenantContext) -> bool:
    if bypass_tenant_filter(ctx):
        return True
    return ctx.current_principal_id == obj.owner_principal_id


@asynccontextmanager
async def handle_error(message: str):
    try:
        yield
    except Exception as e:
        raise InternalServerErrorException(
            message=message,
        ) from e


async def _validate_create_obj(
    session: AsyncSession,
    ctx: TenantContext,
    create_obj: GPUInstanceCreate,
    expected_disk: Optional[List[str]] = None,
) -> Tuple[Optional[int], bool]:
    """Enforce create-time invariants that aren't expressible in the schema.

    Validates the (create-only) k8s object name, then resolves ``spec.volume``
    to a ``persistent_volume_id`` via :func:`_resolve_volume` (shared with the
    stopped-instance spec update). Returns the resolved id (``None`` for
    ephemeral volumes) and whether the server enrolled this new instance
    in persistent system storage.
    """

    validate_k8s_object_name(create_obj.name)
    managed_id = await enforce(session, ctx, create_obj, create=True)
    persist = managed_id is not None and system_disk.enabled()
    if expected_disk is not None and expected_disk != [
        "persistent" if persist else "temporary"
    ]:
        raise ConflictException(
            message="System disk policy changed. Review storage before creating.",
            details={"code": "system_disk_policy_changed"},
        )
    if managed_id is not None:
        if persist:
            system_disk.validate_base(create_obj.spec)
            system_disk.platform_storage(create_obj.spec)
            await system_disk.admit_new(
                session,
                create_obj.owner_principal_id,
                create_obj.cluster_id,
                managed_id,
            )
        return managed_id, persist

    volume_id = await _resolve_volume(
        session,
        ctx,
        owner_principal_id=create_obj.owner_principal_id,
        volume=create_obj.spec.volume,
    )
    return volume_id, False


async def _resolve_volume(
    session: AsyncSession,
    ctx: TenantContext,
    *,
    owner_principal_id: int,
    volume: Optional[GPUInstanceVolume],
) -> Optional[int]:
    """Resolve ``spec.volume`` to a ``persistent_volume_id`` at creation only.

    - ``spec.volume`` is required, and exactly one of ``ephemeral``,
      ``persistent``, ``persistentTemplate`` must be set.
    - ``ephemeral``: no FK; returns ``None``.
    - ``persistent``: existing PV by ``(owner, name)``; returns its id.
    - ``persistentTemplate``: its name must not yet exist and its type must
      reference an existing PV type by name; the template is provisioned inline
      (``auto_commit=False``, committed by the caller's row write) and the new
      PV's id is returned.
    """

    if volume is None:
        raise InvalidException(
            message=(
                "spec.volume is required: set exactly one of "
                "ephemeral, persistent, persistentTemplate"
            ),
        )
    volume_choices_set = [
        name
        for name, value in (
            ("ephemeral", volume.ephemeral),
            ("persistent", volume.persistent),
            ("persistentTemplate", volume.persistent_template),
        )
        if value is not None
    ]
    if len(volume_choices_set) != 1:
        raise InvalidException(
            message=(
                "spec.volume must specify exactly one of "
                "ephemeral, persistent, persistentTemplate; "
                f"got {volume_choices_set or 'none'}"
            ),
        )

    if volume.persistent is not None:
        pv = await GPUInstancePersistentVolume.first_by_fields(
            session=session,
            fields={
                "owner_principal_id": owner_principal_id,
                "name": volume.persistent.name,
            },
        )
        if pv is None or pv.is_deleting():
            raise InvalidException(
                message=(
                    f"GPU instance persistent volume "
                    f"'{volume.persistent.name}' not found or is being deleted"
                ),
            )
        return pv.id

    if (template := volume.persistent_template) is not None:
        existing = await GPUInstancePersistentVolume.first_by_fields(
            session=session,
            fields={
                "owner_principal_id": owner_principal_id,
                "name": template.name,
            },
        )
        if existing is not None:
            raise InvalidException(
                message=(
                    f"GPU instance persistent volume '{template.name}' "
                    "already exists; use spec.volume.persistent to reference it"
                ),
            )

        pvt = await resolve_pv_type_for_ctx(
            session,
            ctx,
            owner_principal_id=owner_principal_id,
            name=template.spec.type_,
        )
        if pvt is None or pvt.is_deleting():
            raise InvalidException(
                message=(
                    f"GPU instance persistent volume type "
                    f"'{template.spec.type_}' not found or is being deleted"
                ),
            )

        if await managed_type(session, owner_principal_id, pvt.id):
            raise ConflictException(
                message="Personal workspaces are provisioned automatically"
            )
        pv = GPUInstancePersistentVolume(
            name=template.name,
            spec=template.spec,
            owner_principal_id=owner_principal_id,
            creator_id=ctx.user.id,
            persistent_volume_type_id=pvt.id,
        )
        created = await GPUInstancePersistentVolume.create(
            session=session,
            source=pv,
            auto_commit=False,
        )
        return created.id

    return None


async def _resolve_type_snapshot(
    session: AsyncSession,
    *,
    cluster_id: Optional[int],
    type_name: str,
    resources: Optional[GPUInstanceResources] = None,
) -> str:
    """Resolve ``spec.type_`` to the persisted instance type's snapshot.

    Looks up the active (non-soft-deleted) :class:`GPUInstanceType` for the
    target cluster and returns its ``snapshot`` to stamp onto the instance. A
    missing or soft-deleted type means the instance references a type the
    cluster does not offer, so it is a client error
    (:class:`InvalidException`) rather than an instance created against a
    non-existent type.
    """
    row = await GPUInstanceType.first_by_fields(
        session=session,
        fields={
            "cluster_id": cluster_id,
            "name": type_name,
            "deleted_at": None,
        },
    )
    if row is None:
        raise InvalidException(
            message=(
                f"GPU instance type '{type_name}' not found in " f"cluster {cluster_id}"
            ),
        )
    resource_api.validate_resources(resources, row.spec)
    return row.snapshot


async def _types_by_snapshot(
    session: AsyncSession,
    instances: List[Union[GPUInstance, GPUInstancePublic]],
) -> Dict[str, GPUInstanceType]:
    """``{snapshot: row}`` for every type stamped on the given instances, in
    one query.

    The key is each instance's own server-stamped ``type_snapshot`` — never a
    client input — and it is globally unique
    (``uq_gpu_instance_type_snapshot``), so a resolved row is exactly the
    definition the visible instance was stamped against. The summary therefore
    inherits the instance's own visibility and cannot cross tenants.
    Soft-deleted types still resolve: the instance legitimately points at the
    definition it was created against.
    """
    snapshots = sorted({i.type_snapshot for i in instances if i.type_snapshot})
    if not snapshots:
        return {}
    rows = await session.exec(
        select(GPUInstanceType).where(GPUInstanceType.snapshot.in_(snapshots))
    )
    return {row.snapshot: row for row in rows.all()}


def _type_summary_detail(
    row: GPUInstanceType,
) -> Optional[GPUInstanceTypePublic]:
    """Project a persisted type row into the read-only summary carried by
    ``GPUInstancePublic.type_snapshot_detail``."""
    return GPUInstanceTypePublic.model_validate(row, from_attributes=True)


def _public_with_type_rows(
    instance: GPUInstance, type_rows: Dict[str, GPUInstanceType]
) -> GPUInstancePublic:
    """Build the public payload carrying the resolved type summary, so every
    response renders the instance's type from the definition the server
    stamped rather than from ``description``."""
    public = GPUInstancePublic.model_validate(instance, from_attributes=True)
    row = type_rows.get(instance.type_snapshot or "")
    if row is not None:
        public.type_snapshot_detail = _type_summary_detail(row)
    return public


async def _to_public_with_type(
    session: AsyncSession, instance: GPUInstance
) -> GPUInstancePublic:
    """Resolve the stamped snapshot to its type row and attach the summary to
    the public payload (single-row routes)."""
    return _public_with_type_rows(
        instance, await _types_by_snapshot(session, [instance])
    )


async def _inject_type_snapshot_detail_into_event(event) -> None:
    """Populate ``type_snapshot_detail`` on a watch event so the streamed
    payload matches the REST response — otherwise a UI in watch mode would
    overwrite a fully rendered row with one missing the type summary."""
    if event.type == EventType.DELETED:
        return
    instance = event.data
    if not isinstance(instance, GPUInstancePublic) or instance.id is None:
        return
    if not instance.type_snapshot:
        return
    async with async_session() as session:
        row = (await _types_by_snapshot(session, [instance])).get(
            instance.type_snapshot
        )
    if row is not None:
        instance.type_snapshot_detail = _type_summary_detail(row)


def _build_create_source(
    create_obj: GPUInstanceCreate,
    creator_id: int,
    persistent_volume_id: Optional[int],
    type_snapshot: str,
) -> dict:
    # Resolve {{generated_*}} placeholders before persisting: the stored spec
    # must carry the concrete values so stop/start replays and UI access links
    # see the same credential.
    substitute_generated_placeholders(create_obj.spec)
    source: dict = create_obj.model_dump()
    source["creator_id"] = creator_id
    source["type_snapshot"] = type_snapshot
    if persistent_volume_id is not None:
        source["persistent_volume_id"] = persistent_volume_id
    return source


def _same_capacity(original: str, requested: str) -> bool:
    """Compare Kubernetes quantities without rounding either value to bytes."""
    try:
        with localcontext() as ctx:
            # The largest binary suffix (Ei) can add 19 significant digits.
            ctx.prec = max(len(original), len(requested)) + 19
            ctx.traps[Inexact] = True
            size = parse_quantity(original)
            return size.is_finite() and size > 0 and size == parse_quantity(requested)
    except (DecimalException, ValueError):
        return False


async def _validate_volume_edit(
    session: AsyncSession, instance: GPUInstance, spec: GPUInstanceSpec
):
    """Keep the stopped Worker's mount identifiable on resume and deletion."""
    original = instance.spec.volume
    requested = spec.volume
    volume_id = instance.persistent_volume_id
    if volume_id is not None and spec.volume_mount != instance.spec.volume_mount:
        raise InvalidException(
            message="Cannot change an existing persistent volume mount path"
        )
    if requested == original:
        return
    # The Operator keeps spec.volume immutable even while stopped. Accept
    # equivalent units but always replay the Worker's original quantity.
    if (
        volume_id is None
        and original
        and original.ephemeral
        and requested
        and requested.ephemeral
        and requested == GPUInstanceVolume(ephemeral=requested.ephemeral)
    ):
        if not _same_capacity(
            original.ephemeral.capacity, requested.ephemeral.capacity
        ):
            raise InvalidException(
                message="Cannot change an existing ephemeral volume capacity"
            )
        requested.ephemeral.capacity = original.ephemeral.capacity
        return
    # An old template can be retained as a direct reference. A different
    # volume reusing its name must never replace the original database row.
    template = original and original.persistent_template
    if (
        volume_id is not None
        and template
        and requested == GPUInstanceVolume(persistent={"name": template.name})
    ):
        pv = await session.get(GPUInstancePersistentVolume, volume_id)
        if (
            pv
            and pv.owner_principal_id == instance.owner_principal_id
            and pv.name == template.name
            and not pv.deleted_at
            and not pv.is_deleting()
        ):
            return
    raise InvalidException(message="Cannot replace an existing GPU instance volume")


async def _build_update_source(
    session: AsyncSession,
    ctx: TenantContext,
    update_obj: GPUInstanceUpdate,
    existing_obj: GPUInstance,
) -> dict:
    """Filter ``update_obj`` down to the fields that may actually change.

    ``display_name`` / ``description`` are metadata and may change from any
    phase. ``spec`` is a full replacement carrying every field except the
    instance ``name``; the client always PUTs the whole desired spec, and what
    it changed decides the gate:

    - ``spec.sshPublicKeys`` alone may change from any phase (keys are resynced
      to the worker live), so an edit whose only diff is the SSH key list is
      accepted while the instance is running.
    - any other field change requires the instance to be Stopped; such an edit
      takes effect on the next ``/start`` when the controller re-applies the
      spec to the worker CR.

    A stopped edit keeps the original volume identity. Converting a legacy
    template into a reference to the same volume preserves the existing FK.
    """
    source: dict = {}

    fields_set = update_obj.model_fields_set
    if "display_name" in fields_set:
        source["display_name"] = update_obj.display_name
    if "description" in fields_set:
        source["description"] = update_obj.description

    if "spec" in fields_set and update_obj.spec is not None:
        new_spec = update_obj.spec
        if not existing_obj.is_stopped():
            # Only the SSH key list is editable while running; reject an edit
            # that touches any other field until the instance is stopped.
            if _spec_changes_beyond_ssh(new_spec, existing_obj.spec):
                raise InvalidException(
                    message=(
                        "Only spec.sshPublicKeys can be updated while the GPU "
                        "instance is running; stop it to change any other "
                        "configuration"
                    ),
                )
            # SSH-only edit: the volume is unchanged, so the FK stays put.
            source["spec"] = new_spec
            return source

        await _validate_volume_edit(session, existing_obj, new_spec)
        if await retaining_edit(session, ctx, existing_obj, new_spec):
            source["spec"] = new_spec
            return source
        await enforce(session, ctx, existing_obj, edit=new_spec)
        # Resolve {{generated_*}} placeholders in the accepted spec, same as at
        # create: the stored spec must carry concrete values.
        substitute_generated_placeholders(new_spec)
        source["spec"] = new_spec
        source["persistent_volume_id"] = existing_obj.persistent_volume_id
        # Resource edits recheck entitlements. Only type changes repin the snapshot.
        type_changed = new_spec.type_ != existing_obj.spec.type_
        if type_changed or new_spec.resources != existing_obj.spec.resources:
            snapshot = await _resolve_type_snapshot(
                session,
                cluster_id=existing_obj.cluster_id,
                type_name=new_spec.type_,
                resources=new_spec.resources,
            )
            if type_changed:
                source["type_snapshot"] = snapshot

    return source


def _spec_changes_beyond_ssh(
    new_spec: GPUInstanceSpec, current_spec: GPUInstanceSpec
) -> bool:
    """Whether ``new_spec`` differs from ``current_spec`` in any field other than
    ``ssh_public_keys`` — the one field editable while the instance runs."""
    ignore_ssh = {"ssh_public_keys": None}
    return new_spec.model_copy(update=ignore_ssh) != current_spec.model_copy(
        update=ignore_ssh
    )


def _build_update_phase_source(existing_obj: GPUInstance, phase: str) -> dict:
    """Stamp ``phase`` onto status, clearing ``phase_message`` so the new phase
    starts clean."""
    base = existing_obj.status or GPUInstanceStatus()
    return {
        "status": base.model_copy(
            update={
                "phase": phase,
                "phase_message": None,
            },
        ),
    }


# Source-phase gates for each lifecycle action. /delete has no gate (allowed
# from any phase, including ``None`` pre-create). The phase categories these
# compose from (``TRANSITIONING_PHASES`` / ``INTERRUPTED_PHASES`` /
# ``FAILED_PHASES``) are owned by the schema.
#
# Starting and NotReady must remain cancellable even when storage checks fail.
_STOP_DISALLOWED_FROM = (
    (TRANSITIONING_PHASES - {GPUInstancePhase.STARTING, GPUInstancePhase.NOT_READY})
    | INTERRUPTED_PHASES
    | FAILED_PHASES
)
# Start resumes an interrupted (Stopped) instance.
_START_ALLOWED_FROM = INTERRUPTED_PHASES


async def _transition_to_phase(
    session: AsyncSession,
    ctx: TenantContext,
    id: int,
    *,
    action: str,
    target_phase: str,
    fail_message: str,
    expected_run: Optional[str] = None,
    expected_match: Optional[List[str]] = None,
) -> GPUInstancePublic:
    """Load + ownership-check the row, gate the transition by ``action``,
    stamp the target phase, and persist. Returns the updated payload with its
    resolved type summary."""
    ret = ensure_writable(
        await GPUInstance.one_by_id(
            session=session,
            id=id,
            for_update=True,
            refresh=True,
        ),
        ctx,
    )

    current_phase = ret.status.phase if ret.status else None
    if action == "stop":
        if not expected_run or expected_run != ret.run_id:
            raise ConflictException(
                message="Run changed or runId missing. Refresh before stopping.",
                details={"code": "instance_run_mismatch"},
            )
        if current_phase is None or current_phase in _STOP_DISALLOWED_FROM:
            raise InvalidException(
                message=(
                    f"GPU instance cannot be stopped from "
                    f"{current_phase or 'pending creation'} phase"
                ),
            )
    elif action == "start":
        if current_phase not in _START_ALLOWED_FROM:
            raise InvalidException(
                message=(
                    f"GPU instance cannot be started from "
                    f"{current_phase or 'pending creation'} phase"
                ),
            )

        managed_id = await enforce(session, ctx, ret)

    elif action == "delete":
        if expected_match != [f'"{ret.run_id}"']:
            raise ConflictException(
                message="If-Match must contain the current quoted runId. Refresh before deleting.",
                details={"code": "instance_run_mismatch"},
            )
        if await legacy_release(session, ret):
            raise ConflictException(
                message="Retain the legacy volume before deletion (releaseWithInstance)",
                details={"code": "legacy_volume_release"},
            )

    source = _build_update_phase_source(ret, target_phase)
    if action == "start":
        source["run_id"] = uuid4().hex
        if managed_id and ret.spec.volume.persistent_template:
            name = ret.spec.volume.persistent_template.name
            source["spec"] = ret.spec.model_copy(
                update={"volume": GPUInstanceVolume(persistent={"name": name})}
            )

    async with handle_error(message=fail_message):
        await ret.update(
            session=session,
            source=source,
        )
        return await _to_public_with_type(session, ret)
