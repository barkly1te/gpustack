"""Admission checks for irreversible principal removal."""

from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import ConflictException
from gpustack.server import principal_removal
from gpustack.server.services import UserService
from gpustack.schemas.principals import (
    OrgRole,
    Principal,
    PrincipalMembership,
    PrincipalType,
)


@pytest.mark.parametrize("principal_kind", list(PrincipalType))
@pytest.mark.parametrize(
    ("model", "label"),
    list(principal_removal._PENDING_RESOURCE_SPECS),
)
@pytest.mark.asyncio
async def test_gpu_resource_family_blocks_removal(
    monkeypatch, principal_kind, model, label
):
    session = MagicMock()
    memberships = MagicMock()
    memberships.all.return_value = []
    memberships.first.return_value = None
    session.exec = AsyncMock(return_value=memberships)

    async def count_resources(
        session, candidate, owner_principal_id, *, include_deleted
    ):
        assert owner_principal_id == 10
        return 1 if candidate is model and include_deleted else 0

    monkeypatch.setattr(principal_removal, "_count_resources", count_resources)

    with pytest.raises(ConflictException) as excinfo:
        await principal_removal.ensure_principal_removable(session, 10, principal_kind)

    details = excinfo.value.details["blockers"]
    assert {"resource_type": label, "count": 1} in details


@pytest.mark.asyncio
async def test_user_api_key_does_not_block_removal(monkeypatch):
    session = MagicMock()
    memberships = MagicMock()
    memberships.all.return_value = []
    session.exec = AsyncMock(return_value=memberships)

    async def count_resources(session, model, owner_principal_id, *, include_deleted):
        if model.__name__ == "ApiKey":
            assert not include_deleted
            return 1
        return 0

    monkeypatch.setattr(principal_removal, "_count_resources", count_resources)

    await principal_removal.ensure_principal_removable(session, 10, PrincipalType.USER)


@pytest.mark.asyncio
async def test_last_effective_org_owner_blocks_removal(monkeypatch):
    session = MagicMock()
    memberships = MagicMock()
    memberships.all.return_value = [20]
    session.exec = AsyncMock(return_value=memberships)
    monkeypatch.setattr(
        principal_removal,
        "_count_resources",
        AsyncMock(return_value=0),
    )
    monkeypatch.setattr(
        principal_removal,
        "has_other_effective_owner",
        AsyncMock(return_value=False),
    )

    with pytest.raises(ConflictException) as excinfo:
        await principal_removal.ensure_principal_removable(
            session, 10, PrincipalType.USER
        )

    details = excinfo.value.details["blockers"]
    assert {"resource_type": "organization_ownerships", "count": 1} in details


@pytest.mark.asyncio
async def test_user_service_runs_removal_precheck_before_delete(monkeypatch):
    session = MagicMock()
    user = MagicMock(id=10, name="alice")
    blocker = ConflictException(message="Principal still owns resources")
    precheck = AsyncMock(side_effect=blocker)
    monkeypatch.setattr("gpustack.server.services.ensure_principal_removable", precheck)

    service = UserService(session)
    with pytest.raises(ConflictException) as excinfo:
        await service.delete(user)

    assert excinfo.value is blocker
    precheck.assert_awaited_once_with(session, 10, PrincipalType.USER)
    user.delete.assert_not_called()


@pytest.mark.asyncio
async def test_only_active_org_ownership_blocks_removal(monkeypatch):
    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(Principal.__table__.create)
        await conn.run_sync(PrincipalMembership.__table__.create)

    async with AsyncSession(engine, expire_on_commit=False) as session:
        deleted_org = Principal(
            id=20, name="deleted-org", kind=PrincipalType.ORG, deleted_at=datetime.now()
        )
        session.add(Principal(id=10, name="alice", kind=PrincipalType.USER))
        session.add(deleted_org)
        session.add(
            PrincipalMembership(
                parent_principal_id=deleted_org.id,
                member_principal_id=10,
                role=OrgRole.OWNER,
            )
        )
        await session.commit()
        monkeypatch.setattr(
            principal_removal,
            "_count_resources",
            AsyncMock(return_value=0),
        )

        await principal_removal.ensure_principal_removable(
            session, 10, PrincipalType.USER
        )

        active_org = Principal(id=21, name="active-org", kind=PrincipalType.ORG)
        session.add(active_org)
        session.add(
            PrincipalMembership(
                parent_principal_id=active_org.id,
                member_principal_id=10,
                role=OrgRole.OWNER,
            )
        )
        await session.commit()

        with pytest.raises(ConflictException):
            await principal_removal.ensure_principal_removable(
                session, 10, PrincipalType.USER
            )

    await engine.dispose()
