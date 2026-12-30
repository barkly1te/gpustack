import asyncio
import json
import sys

import pytest
import pytest_asyncio
import sqlalchemy as sa
from alembic import command
from alembic.config import Config
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from gpustack.api.tenant import TenantContext
from gpustack.schemas import GPUInstance, GPUInstancePersistentVolume as Volume
from gpustack.schemas.principals import Principal


@pytest.fixture
def legacy(tmp_path):
    url = f"sqlite:///{tmp_path / 'volumes.db'}"
    config = Config()
    config.set_main_option("script_location", "gpustack:migrations")
    config.set_main_option("sqlalchemy.url", url)
    engine = sa.create_engine(url)
    with engine.begin() as conn:
        sql = conn.exec_driver_sql
        sql("CREATE TABLE clusters (id INTEGER PRIMARY KEY, deleted_at TIMESTAMP)")
        sql("INSERT INTO clusters(id) VALUES (7),(8)")
        sql(
            """CREATE TABLE principals (id INTEGER PRIMARY KEY, name TEXT,
            kind TEXT DEFAULT 'USER', is_active BOOLEAN DEFAULT 1, deleted_at TIMESTAMP)"""
        )
        sql("INSERT INTO principals(id,name) VALUES (1,'a'),(2,'b'),(3,'c')")
        # Use the original columns and constraints without any new model indexes.
        conn.execute(sa.schema.CreateTable(Volume.__table__))
        conn.execute(sa.schema.CreateTable(GPUInstance.__table__))
        for vid, owner in [(10, 1), (11, 1), (20, 2)]:
            conn.execute(
                Volume.__table__.insert().values(
                    id=vid,
                    owner_principal_id=owner,
                    name=f"vol-{vid}",
                    persistent_volume_type_id=1,
                    spec={"type_": "test", "capacity": "10Gi"},
                )
            )
        template = dict(name="vol-10", spec={"type_": "test"}, releaseWithInstance=True)
        volume = dict(persistentTemplate=template)
        conn.execute(
            GPUInstance.__table__.insert().values(
                id=100,
                name="training",
                owner_principal_id=1,
                cluster_id=7,
                persistent_volume_id=10,
                spec=dict(type_="t", image="test", volume=volume),
            )
        )
    command.stamp(config, "b6e37a509d24")
    yield config, engine
    engine.dispose()


def test_upgrade_and_rollback_preserve_legacy_volumes(legacy):
    config, engine = legacy

    def rows():
        with engine.connect() as conn:
            return conn.exec_driver_sql(
                "SELECT * FROM gpu_instance_persistent_volumes ORDER BY id"
            ).all()

    before = rows()
    command.upgrade(config, "head")
    assert sa.inspect(engine).has_table("personal_volume_bindings")
    assert rows() == before
    with engine.begin() as conn:
        conn.exec_driver_sql("PRAGMA foreign_keys=ON")
        insert = "INSERT INTO personal_volume_bindings VALUES (?, ?, ?)"
        with pytest.raises(sa.exc.IntegrityError):
            conn.exec_driver_sql(insert, (2, 7, 10))
        conn.exec_driver_sql(insert, (1, 7, 10))
        with pytest.raises(sa.exc.IntegrityError):
            conn.exec_driver_sql(insert, (1, 8, 10))
    command.downgrade(config, "b6e37a509d24")
    assert not sa.inspect(engine).has_table("personal_volume_bindings")
    assert not sa.inspect(engine).get_indexes(Volume.__tablename__)
    assert rows() == before


@pytest_asyncio.fixture
async def db(legacy):
    config, engine = legacy
    command.upgrade(config, "head")
    db = create_async_engine(engine.url.set(drivername="sqlite+aiosqlite"))

    @sa.event.listens_for(db.sync_engine, "connect")
    def enable_fk(conn, _):
        conn.execute("PRAGMA foreign_keys=ON")

    yield db
    await db.dispose()


def personal(uid):
    return TenantContext(
        Principal(id=uid), False, uid, None, {7, 8}, current_is_personal_scope=True
    )


@pytest.mark.asyncio
async def test_read_only_preview(db):
    from gpustack.gpu_instances.personal_volumes import preview

    async with AsyncSession(db) as session:
        await session.exec(sa.text("PRAGMA query_only=ON"))
        report = await preview(session, 1, 7)
        assert report == await preview(session, 1, 7)
        assert report["status"] == "multiple"
        first, detached = report["volumes"]
        (mount,) = first["mounts"]
        assert mount["instance_id"] == 100 and mount["release_with_instance"]
        assert detached["id"] == 11 and not detached["cluster_known"]
        assert (await preview(session, 2, 7))["status"] == "single"
        assert (await preview(session, 3, 7))["status"] == "none"
        count = sa.text("SELECT count(*) FROM personal_volume_bindings")
        assert await session.scalar(count) == 0


@pytest.mark.asyncio
async def test_concurrent_choices_have_one_winner(db):
    from gpustack.gpu_instances.personal_volumes import register

    async def attempt(vid):
        async with AsyncSession(db) as session, session.begin():
            await register(session, personal(1), 7, vid)
            return vid

    results = await asyncio.gather(attempt(10), attempt(11), return_exceptions=True)
    assert sum(isinstance(r, sa.exc.IntegrityError) for r in results) == 1
    async with db.connect() as conn:
        rows = await conn.execute(sa.text("SELECT * FROM personal_volume_bindings"))
        assert rows.one() == (1, 7, next(r for r in results if isinstance(r, int)))


@pytest.mark.asyncio
async def test_identity_and_cluster_isolation(db):
    from gpustack.gpu_instances.personal_volumes import preview, register

    async with AsyncSession(db) as session:
        await register(session, personal(1), 7, 10)
        await session.exec(sa.text("UPDATE principals SET name='renamed' WHERE id=1"))
        await session.exec(sa.text("INSERT INTO principals(id,name) VALUES (4,'a')"))
        assert (await preview(session, 1, 7))["bound_volume_id"] == 10
        assert (await preview(session, 4, 7))["volumes"] == []
        denied = [(4, 7, 10), (2, 7, 10), (1, 8, 10), (1, 8, None), (1, 9, 11)]
        for uid, cluster, vid in denied:
            with pytest.raises(ValueError):
                await register(session, personal(uid), cluster, vid)
        await register(session, personal(1), 8, 11)
        await register(session, personal(4), 7, None)
        assert (await preview(session, 1, 8))["bound_volume_id"] == 11
        assert (await preview(session, 4, 7))["reserved"]
        await session.exec(sa.text("UPDATE principals SET kind='ORG' WHERE id=3"))
        with pytest.raises(ValueError, match="personal account"):
            await register(session, personal(3), 7, None)


@pytest.mark.asyncio
async def test_conflicting_ownership_discloses_no_foreign_details(db):
    from gpustack.gpu_instances.personal_volumes import preview, register

    async with AsyncSession(db) as session:
        await session.exec(sa.text("UPDATE gpu_instances SET persistent_volume_id=20"))
        a, b = [await preview(session, uid, 7) for uid in (1, 2)]
        assert a["status"] == b["status"] == "conflict"
        assert a["conflicting_instance_ids"] == [100]
        assert "vol-20" not in json.dumps(a)
        assert "100" not in json.dumps(b)
        for uid, vid in [(1, 11), (2, 20)]:
            with pytest.raises(ValueError):
                await register(session, personal(uid), 7, vid)
        other = await preview(session, 1, 8)
        assert other["status"] == "single" and other["volumes"][0]["id"] == 11
        await register(session, personal(1), 8, 11)


@pytest.mark.asyncio
async def test_invalid_database_url_is_redacted(monkeypatch, capsys):
    from gpustack.gpu_instances.personal_volumes import _main

    monkeypatch.setenv("GPUSTACK_DATABASE_URL", "invalid://private-value")
    monkeypatch.setattr(sys, "argv", ["preview", "--cluster-id", "7"])
    with pytest.raises(SystemExit):
        await _main()
    assert "private-value" not in capsys.readouterr().err


@pytest.mark.asyncio
async def test_registration_rechecks_cached_volume_after_delete_starts(db):
    from gpustack.gpu_instances.personal_volumes import register
    from gpustack.schemas.gpu_instance_persistent_volumes import PersonalVolumeBinding

    async with AsyncSession(db, expire_on_commit=False) as session:
        cached = await session.get(Volume, 20)
        await session.commit()
        async with AsyncSession(db) as other, other.begin():
            await other.execute(
                sa.update(Volume)
                .where(Volume.id == 20)
                .values(status={"phase": "Deleting"})
            )
        assert not cached.is_deleting()
        with pytest.raises(ValueError):
            await register(session, personal(2), 7, 20)
        assert not await session.get(PersonalVolumeBinding, (2, 7))
