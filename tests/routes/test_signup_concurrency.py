"""Concurrent first-time account creation exercises real route transactions."""

import asyncio

import pytest
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.exceptions import AlreadyExistsException, ConflictException
from gpustack.routes import auth, users
from gpustack.schemas.principals import Principal, PrincipalType
from gpustack.schemas.request_priority_classes import RequestPriorityClass
from gpustack.schemas.user_passwords import UserPassword


@pytest.mark.asyncio
@pytest.mark.parametrize("sso", [False, True], ids=["admin", "sso"])
async def test_concurrent_signup_resolves_one_active_user(tmp_path, sso):
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path}/signup.db")
    try:
        async with engine.begin() as conn:
            for model in (Principal, RequestPriorityClass, UserPassword):
                await conn.run_sync(model.__table__.create)
        # An organization shares the string in its own name partition.
        async with AsyncSession(engine) as db:
            db.add(Principal(name="participant", kind=PrincipalType.ORG))
            await db.commit()

        start = asyncio.Barrier(2)

        async def signup():
            async with AsyncSession(engine, expire_on_commit=False) as db:
                await start.wait()
                if sso:
                    return await auth._resolve_or_provision_external_user(
                        db, "participant", auth.AuthProviderEnum.OIDC
                    )
                return await users.create_user(
                    db, users.UserCreate(username="participant", source="OIDC")
                )

        outcomes = await asyncio.gather(signup(), signup(), return_exceptions=True)
        async with AsyncSession(engine, expire_on_commit=False) as db:
            account = (
                await db.exec(
                    select(Principal).where(
                        Principal.name == "participant",
                        Principal.kind == PrincipalType.USER,
                    )
                )
            ).one()
            if sso:
                assert [result.id for result in outcomes] == [account.id, account.id]
            else:
                assert sum(isinstance(r, AlreadyExistsException) for r in outcomes) == 1
                assert [r.id for r in outcomes if not isinstance(r, Exception)] == [
                    account.id
                ]
            with pytest.raises(ConflictException):
                await auth._resolve_or_provision_external_user(
                    db, "participant", auth.AuthProviderEnum.SAML
                )
    finally:
        await engine.dispose()
