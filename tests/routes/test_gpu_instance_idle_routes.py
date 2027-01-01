from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.auth import get_current_user
from gpustack.api.exceptions import register_handlers
from gpustack.api.tenant import TenantContext, get_tenant_context
from gpustack.gpu_instances import idle
from gpustack.gpu_instances.activity import current_run
from gpustack.routes.routes import v1_base_router, versioned_prefix
from gpustack.schemas.gpu_instances import GPUInstance
from gpustack.schemas.principals import PrincipalType
from gpustack.server.db import get_session
from tests.fixtures.gpu_instance_activity import (
    MINUTE,
    NOW,
    idle_engine,
    instance,
    quiet,
)

URL = "/v2/gpu-instances/1/idle"
RUN = current_run(instance(owner_principal_id=11), "pod")


@pytest_asyncio.fixture
async def api(monkeypatch):
    engine = await idle_engine(owner_principal_id=RUN.owner_principal_id)
    user = SimpleNamespace(id=11, kind=PrincipalType.USER, is_admin=False)
    state = SimpleNamespace(
        engine=engine,
        now=NOW - MINUTE,
        ctx=TenantContext(user, False, 11, None, current_is_personal_scope=True),
    )
    monkeypatch.setattr(idle, "utc_now", lambda: state.now)
    state.recorder = idle.IdleRecorder(idle.utc_now, warning_minutes=239)

    async def sessions():
        async with AsyncSession(engine) as session:
            yield session

    app = FastAPI()
    register_handlers(app)
    app.include_router(v1_base_router, prefix=versioned_prefix)
    app.dependency_overrides[get_current_user] = lambda: state.ctx.user
    app.dependency_overrides[get_tenant_context] = lambda: state.ctx
    app.dependency_overrides[get_session] = sessions
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            state.client = client
            yield state
    finally:
        await engine.dispose()


async def advance(api, count=1, **work):
    async with AsyncSession(api.engine) as session:
        for _ in range(count):
            api.now += MINUTE
            compute, access = quiet(RUN, api.now)
            review = await api.recorder.record(
                session,
                RUN,
                workload="workspace",
                compute=replace(compute, **work),
                access=access,
            )
        await session.commit()
        return review


async def warning(api):
    review = await advance(api, 2)
    return {"runId": RUN.run_id, "warningId": review.warning.id}


async def persisted(api):
    async with AsyncSession(api.engine) as session:
        row = await GPUInstance.one_by_id(session, 1)
        assert row.is_ready()
        return idle.current_review(row, await idle.get_record(session, 1))


async def receipt(api, reply, delivered):
    async with AsyncSession(api.engine) as session:
        accepted = await idle.record_delivery(
            session, RUN, reply["warningId"], delivered=delivered
        )
        await session.commit()
        return accepted


@pytest.mark.asyncio
async def test_lead_boundary_and_delivery_retries_never_imply_read_or_stop(api):
    api.recorder = idle.IdleRecorder(idle.utc_now, warning_minutes=15)
    assert (await advance(api, 225)).warning is None
    review = await advance(api)
    response = await api.client.get(URL)
    assert response.status_code == 200
    assert "no-store" in response.headers["cache-control"]
    body = response.json()
    assert body["complete"] and body["missing"] == []
    assert body["state"] == "observing" and body["lastActiveAt"] is None
    assert datetime.fromisoformat(body["expectedAt"]) == api.now + 15 * MINUTE
    assert datetime.fromisoformat(body["serverTime"]) == api.now
    notice = body["warning"]
    assert notice["delivery"] == "pending" and notice["readAt"] is None
    assert datetime.fromisoformat(notice["createdAt"]) == api.now
    assert (await api.client.get(URL)).json() == body
    assert await persisted(api) == review
    reply = {"runId": body["runId"], "warningId": notice["id"]}
    assert await receipt(api, reply, False)
    after = await advance(api, 16)
    assert after.reason == "idle" and after.warning.id == notice["id"]
    assert after.warning.delivery == "failed" and after.warning.read_at is None
    assert await receipt(api, reply, True)
    assert await receipt(api, reply, False)
    after = await persisted(api)
    assert after.warning.delivery == "delivered" and after.warning.read_at is None
    ack = await api.client.put(URL + "/acknowledge", json=reply)
    assert datetime.fromisoformat(ack.json()["warning"]["readAt"]) == api.now
    assert (await api.client.put(URL + "/acknowledge", json=reply)).json() == ack.json()
    assert (await persisted(api)).version == after.version + 1


@pytest.mark.asyncio
async def test_continue_resets_once_and_invalidates_old_receipts(api):
    reply = await warning(api)
    before = await persisted(api)
    api.now += MINUTE / 2
    result = await api.client.put(
        URL + "/continue", json=reply, headers={"X-GPUStack-Expected-Actor": "11"}
    )
    assert result.status_code == 200
    assert result.json()["warning"] is None and result.json()["state"] == "active"
    after = await persisted(api)
    assert after.activity_seq == before.activity_seq + 1
    assert (
        after.last_active_at == api.now and after.covered_until == before.covered_until
    )
    assert after.expected_at == api.now + idle.IDLE_PERIOD
    assert not await receipt(api, reply, True)
    api.now += MINUTE / 2
    assert (await api.client.put(URL + "/continue", json=reply)).status_code == 200
    assert await persisted(api) == after
    assert (await api.client.put(URL + "/acknowledge", json=reply)).status_code == 409
    later = await advance(api, 2)
    assert later.expected_at > after.expected_at  # one missed interval resets coverage
    assert later.warning.id != reply["warningId"]
    assert (await api.client.put(URL + "/continue", json=reply)).status_code == 200
    assert await persisted(api) == later


@pytest.mark.asyncio
async def test_creator_and_scope_required_even_for_admin_or_system(api):
    reply = await warning(api)
    before = await persisted(api)
    for user_id, kind, principal, admin in [
        (12, PrincipalType.USER, 12, False),
        (11, PrincipalType.USER, 8, False),
        (12, PrincipalType.USER, None, True),
        (11, PrincipalType.SYSTEM, 11, False),
    ]:
        user = SimpleNamespace(id=user_id, kind=kind)
        api.ctx = TenantContext(
            user,
            admin,
            principal,
            None,
            current_is_personal_scope=principal is not None,
        )
        assert (await api.client.get(URL)).status_code == 404
        for action in ("/continue", "/acknowledge"):
            assert (await api.client.put(URL + action, json=reply)).status_code == 404
    assert await persisted(api) == before


@pytest.mark.asyncio
async def test_wrong_run_or_warning_and_extra_payload_are_refused(api, caplog):
    assert (await api.client.get(URL)).json()["state"] == "unknown"
    reply = await warning(api)
    before = await persisted(api)
    for action in ("/continue", "/acknowledge"):
        response = await api.client.put(
            URL + action, json=reply, headers={"X-GPUStack-Expected-Actor": "12"}
        )
        assert response.status_code == 412
        for field in reply:
            wrong = {**reply, field: "a" * 32}
            assert (await api.client.put(URL + action, json=wrong)).status_code == 409
        bad = dict(reply, detail="private content")
        response = await api.client.put(URL + action, json=bad)
        assert response.status_code == 422 and bad["detail"] not in response.text
    assert bad["detail"] not in caplog.text and await persisted(api) == before
    async with AsyncSession(api.engine) as session:
        record = await idle.get_record(session, 1)
        reply["runId"] = "b" * 32
        old = {**record.payload["run"], "run_id": reply["runId"]}
        record.payload = {**record.payload, "run": old}
        await session.commit()
    result = (await api.client.get(URL)).json()
    assert result["runId"] == RUN.run_id and result["warning"] is None
    assert result["checkedAt"] is None and result["state"] == "unknown"
    assert (await api.client.put(URL + "/continue", json=reply)).status_code == 409


@pytest.mark.parametrize(
    "cause", ["stale", "busy", "missing", "restart", "cluster", "volume"]
)
@pytest.mark.asyncio
async def test_superseded_warning_is_not_actionable(api, cause):
    reply = await warning(api)
    if cause == "stale":
        api.now += 3 * MINUTE
    elif cause in ("cluster", "volume"):
        async with AsyncSession(api.engine) as session:
            row = await GPUInstance.one_by_id(session, 1)
            field = "cluster_id" if cause == "cluster" else "persistent_volume_id"
            setattr(row, field, getattr(row, field) + 1)
            await session.commit()
    elif cause == "restart":
        api.recorder = idle.IdleRecorder(idle.utc_now)
        await advance(api)
    else:
        await advance(api, cpu=1 if cause == "busy" else None)
    body = (await api.client.get(URL)).json()
    assert body["warning"] is None
    if cause in ("stale", "missing"):
        assert body["expectedAt"] is None and body["state"] == "unknown"
        assert body["complete"] is False
        assert body["missing"] == ["stale" if cause == "stale" else "cpu"]
    assert not await receipt(api, reply, True)
    for action in ("/continue", "/acknowledge"):
        assert (await api.client.put(URL + action, json=reply)).status_code == 409


@pytest.mark.parametrize("lead", [-1, 0, 240, True, 1.5])
def test_invalid_warning_lead(lead):
    with pytest.raises(ValueError):
        idle.IdleRecorder(warning_minutes=lead)
