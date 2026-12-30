"""Private save ledger. The caller owns each transaction, not the transport."""

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from hashlib import sha256
from typing import Annotated, Literal, Optional, Union
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator
from sqlalchemy import update
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.schemas.common import pydantic_camel_case_generator
from gpustack.schemas.gpu_instances import GPUInstance, GPUInstanceVersion as Version

ID = Annotated[str, Field(pattern=r"^[0-9a-f]{12}4[0-9a-f]{3}[89ab][0-9a-f]{15}$")]
Digest = Annotated[str, Field(pattern=r"^sha256:[0-9a-f]{64}$")]
Number = Annotated[int, Field(gt=0, lt=2**63)]
ErrorCode = Literal[
    "busy", "canceled", "incompatible", "unavailable", "integrity", "conflict"
]


class Run(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, hide_input_in_errors=True
    )
    owner_principal_id: Number
    instance_id: Number
    environment_id: ID
    run_id: ID


class SaveRequest(Run):
    request_id: ID
    version: Number
    base_digest: Digest
    architecture: Literal["amd64", "arm64", "loong64", "ppc64le", "riscv64", "s390x"]
    parent_digest: Optional[Digest] = None

    @model_validator(mode="after")
    def check_parent(self):
        if (self.version == 1) != (self.parent_digest is None):
            raise ValueError("Invalid save parent")
        return self


class Ready(SaveRequest):
    content_digest: Digest
    status: Literal["ready"]
    manifest_digest: Digest

    @model_validator(mode="after")
    def check_digest(self):
        # Compact UTF-8 in declaration order; every string is restricted ASCII.
        data = self.model_dump_json(
            exclude={"status", "manifest_digest"}, exclude_none=True
        )
        if self.manifest_digest != "sha256:" + sha256(data.encode()).hexdigest():
            raise ValueError("Invalid manifest digest")
        return self


class Failed(SaveRequest):
    status: Literal["failed"]
    error_code: ErrorCode


_result = TypeAdapter(Annotated[Union[Ready, Failed], Field(discriminator="status")])


class AuthenticatedPublisher(ABC):
    """Server-only trust boundary. There is deliberately no default adapter."""

    @abstractmethod
    def verified_result(self, cluster_id: int, request: SaveRequest) -> dict:
        """Verify cluster authentication and definitive outcome without I/O.

        Require durable private content verification for success. Raise on ambiguity.
        """


def _scope(record):
    return record.cluster_id, record.owner_principal_id, record.environment_id


async def _lock(session: AsyncSession, run: Run):
    instance = await GPUInstance.one_by_id(
        session, run.instance_id, for_update=True, refresh=True
    )
    if (
        not instance
        or instance.deleted_at
        or not instance.cluster_id
        or not instance.is_ready()
        or instance.owner_principal_id != run.owner_principal_id
        or instance.environment_id != run.environment_id
        or instance.run_id != run.run_id
    ):
        raise ValueError("Inactive save target")
    row = await session.get(
        Version, run.instance_id, with_for_update=True, populate_existing=True
    )
    if row and _scope(row) != _scope(instance):
        raise ValueError("Wrong save scope")
    return instance, row


def _head(row: Version) -> Optional[Ready]:
    head = Ready.model_validate(row.head) if row.head is not None else None
    if bool(head) != (row.confirmed_at is not None):
        raise ValueError("Missing save confirmation")
    if row.save_state not in ("pending", "ready", "failed"):
        raise ValueError("Unknown save state")
    if row.save_state == "ready":
        if not head or any(
            getattr(head, k) != getattr(row, k) for k in SaveRequest.model_fields
        ):
            raise ValueError("Unverified save")
    elif not head and (row.version != 1 or row.parent_digest is not None):
        raise ValueError("Missing parent")
    elif head and (
        head.version + 1 != row.version
        or head.manifest_digest != row.parent_digest
        or head.request_id == row.request_id
        or head.instance_id != row.instance_id
        or head.owner_principal_id != row.owner_principal_id
        or head.environment_id != row.environment_id
        or head.base_digest != row.base_digest
        or head.architecture != row.architecture
    ):
        raise ValueError("Invalid parent")
    return head


async def begin_save(
    session: AsyncSession, run: Run, *, base_digest: str, architecture: str
) -> SaveRequest:
    """Pin trusted image facts. Commit before dispatching outside this transaction."""
    instance, row = await _lock(session, run)
    head = _head(row) if row else None
    if row and (row.base_digest != base_digest or row.architecture != architecture):
        raise ValueError("Incompatible image")
    if row and row.save_state == "pending":
        if row.run_id != run.run_id:
            raise ValueError("Unresolved previous save")
        return SaveRequest.model_validate(row, from_attributes=True)
    request = SaveRequest(
        **run.model_dump(),
        request_id=uuid4().hex,
        version=head.version + 1 if head else 1,
        parent_digest=head.manifest_digest if head else None,
        base_digest=base_digest,
        architecture=architecture,
    )
    values = dict(**request.model_dump(), save_state="pending", error_code=None)
    if row:
        row.sqlmodel_update(values)
    else:
        session.add(Version(cluster_id=instance.cluster_id, **values))
    await session.flush()
    return request


async def confirm_save(
    session: AsyncSession,
    expected: SaveRequest,
    publisher: Optional[AuthenticatedPublisher] = None,
    *,
    current: Optional[Run] = None,
) -> Literal["ready", "failed"]:
    """Reconcile a prior request only with an explicitly pinned current run."""
    if not isinstance(publisher, AuthenticatedPublisher):
        raise PermissionError("No authenticated publisher")
    instance, row = await _lock(session, current or expected)
    if (
        not row
        or row.save_state != "pending"
        or SaveRequest.model_validate(row, from_attributes=True) != expected
    ):
        raise ValueError("No matching pending save")
    _head(row)
    raw = publisher.verified_result(instance.cluster_id, expected)
    result = _result.validate_python(raw)
    echoed = result.model_dump(include=set(SaveRequest.model_fields))
    if echoed != expected.model_dump() or raw != result.model_dump(exclude_none=True):
        raise ValueError("Mismatched receipt")
    values = {"save_state": result.status}
    if isinstance(result, Ready):
        values.update(
            head=result.model_dump(exclude_none=True),
            confirmed_at=datetime.now(timezone.utc),
        )
    else:
        values.update(error_code=result.error_code)
    changed = await session.exec(
        update(Version)
        .filter_by(**expected.model_dump(), save_state="pending")
        .values(**values)
    )
    if changed.rowcount != 1:
        raise ValueError("Superseded save")
    return result.status


class VersionSummary(BaseModel):
    model_config = ConfigDict(
        alias_generator=pydantic_camel_case_generator, populate_by_name=True
    )
    save_state: Literal["none", "pending", "ready", "failed"] = "none"
    version: Optional[int] = None
    confirmed_at: Optional[datetime] = None
    error_code: Optional[ErrorCode] = None


async def summary(session: AsyncSession, instance: GPUInstance) -> VersionSummary:
    row = await session.get(Version, instance.id, populate_existing=True)
    if not row or _scope(row) != _scope(instance):
        return VersionSummary()
    head = _head(row)
    current = row.run_id == instance.run_id
    return VersionSummary(
        save_state=row.save_state if current or row.save_state == "pending" else "none",
        version=head.version if head else None,
        confirmed_at=row.confirmed_at,
        error_code=row.error_code if current else None,
    )
