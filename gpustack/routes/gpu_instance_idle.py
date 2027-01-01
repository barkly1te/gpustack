"""Creator-only status and explicit replies to recorded idle warnings."""

from typing import Literal, Optional, Tuple

from fastapi import APIRouter, Depends, Response
from pydantic import AwareDatetime, BaseModel, ConfigDict
from pydantic.alias_generators import to_camel

from gpustack.api.exceptions import ConflictException, NotFoundException
from gpustack.api.tenant import assert_resource_visible
from gpustack.gpu_instances import idle
from gpustack.gpu_instances.activity import Identity
from gpustack.schemas.gpu_instances import GPUInstance
from gpustack.schemas.principals import PrincipalType
from gpustack.server.deps import SessionDep, TenantContextDep, require_expected_actor

router = APIRouter()


class Reply(BaseModel):
    model_config = ConfigDict(extra="forbid", alias_generator=to_camel)
    run_id: Identity
    warning_id: Identity


class Status(BaseModel):
    model_config = ConfigDict(alias_generator=to_camel, populate_by_name=True)
    run_id: Optional[str]
    state: Literal["unknown", "excluded", "active", "observing", "idle"] = "unknown"
    reason: str
    complete: bool = False
    missing: Tuple[str, ...] = ("unobserved",)
    server_time: AwareDatetime
    checked_at: Optional[AwareDatetime] = None
    last_active_at: Optional[AwareDatetime] = None
    expected_at: Optional[AwareDatetime] = None
    warning: Optional[idle.IdleWarning] = None


async def _owned(session, ctx, instance_id, *, lock=False):
    row = await GPUInstance.one_by_id(
        session, instance_id, for_update=lock, refresh=True
    )
    message = "GPU instance not found"
    assert_resource_visible(ctx, row, not_found_message=message)
    if (
        row.deleted_at is not None
        or ctx.user.kind != PrincipalType.USER
        or not ctx.current_is_personal_scope
        or ctx.current_principal_id != ctx.user.id
        or row.creator_id != ctx.user.id
        or row.owner_principal_id != ctx.user.id
    ):
        raise NotFoundException(message=message)
    record = await idle.get_record(session, row.id, lock=lock)
    return row, record, idle.current_review(row, record)


def _status(row, review, now):
    if not review:
        return Status(
            run_id=getattr(row, "run_id", None), reason="unobserved", server_time=now
        )
    reason = review.reason
    fresh = review.fresh(now)
    missing = review.missing or (() if fresh else ("stale",))
    valid = review.expected_at is not None and fresh
    if valid:
        state = {"active": "active", "continued": "active", "idle": "idle"}.get(
            reason, "observing"
        )
    else:
        if review.expected_at is not None:
            reason = "stale"
        state = "excluded" if reason == "excluded" else "unknown"
    return Status(
        run_id=review.run.run_id,
        server_time=now,
        state=state,
        reason=reason,
        complete=not missing,
        missing=missing,
        checked_at=review.checked_at,
        last_active_at=review.last_active_at,
        expected_at=review.expected_at if valid else None,
        warning=review.warning if valid else None,
    )


@router.get("/{id}/idle")
async def get_idle(
    session: SessionDep, ctx: TenantContextDep, id: int, response: Response
) -> Status:
    response.headers["Cache-Control"] = "private, no-store"
    row, _, review = await _owned(session, ctx, id)
    return _status(row, review, idle.utc_now())


async def _respond(session, ctx, instance_id, reply, *, resume):
    row, record, review = await _owned(session, ctx, instance_id, lock=True)
    now = idle.utc_now()
    if not review or reply.run_id != review.run.run_id:
        raise ConflictException(message="No matching instance run")
    if resume and review.continued_id == reply.warning_id:
        return _status(row, review, now)
    if not review.accepts(reply.warning_id, now):
        raise ConflictException(message="Idle warning is no longer current")
    if resume:
        changes = dict(
            continued_id=reply.warning_id,
            warning=None,
            last_active_at=now,
            expected_at=now + idle.IDLE_PERIOD,
            reason="continued",
            activity_seq=review.activity_seq + 1,
        )
    elif not review.warning.read_at:
        warning = review.warning.model_copy(
            update={"read_at": now, "delivery": "delivered"}
        )
        changes = dict(warning=warning)
    else:
        return _status(row, review, now)
    review = review.model_copy(update={**changes, "version": review.version + 1})
    record.payload = review.model_dump(mode="json")
    result = _status(row, review, now)
    await session.commit()
    return result


@router.put("/{id}/idle/acknowledge", dependencies=[Depends(require_expected_actor)])
async def acknowledge_idle(
    session: SessionDep, ctx: TenantContextDep, id: int, reply: Reply
) -> Status:
    return await _respond(session, ctx, id, reply, resume=False)


@router.put("/{id}/idle/continue", dependencies=[Depends(require_expected_actor)])
async def continue_instance_use(
    session: SessionDep, ctx: TenantContextDep, id: int, reply: Reply
) -> Status:
    return await _respond(session, ctx, id, reply, resume=True)
