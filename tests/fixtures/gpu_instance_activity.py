from datetime import datetime, timedelta, timezone

from gpustack.gpu_instances.activity import Access, Compute
from gpustack.schemas.gpu_instances import (
    GPUInstance,
    GPUInstanceSpec,
    GPUInstanceStatus,
)

NOW = datetime(2026, 1, 1, 15, tzinfo=timezone.utc)
MINUTE = timedelta(minutes=1)
ENVIRONMENT = "1" * 12 + "4" + "1" * 3 + "8" + "1" * 15
RUN_ID = "2" * 12 + "4" + "2" * 3 + "8" + "2" * 15


def instance(owner_principal_id=11):
    row = GPUInstance(
        id=1,
        name="workspace",
        cluster_id=3,
        creator_id=11,
        owner_principal_id=owner_principal_id,
        persistent_volume_id=1,
        spec=GPUInstanceSpec(
            type_="gpu",
            image="test",
            ports=[{"port": 22}],
            volume={"persistent": {"name": "data"}},
            resources={"accelerator": "2"},
        ),
        status=GPUInstanceStatus(
            phase="Ready",
            node_name="node",
            ports=[{"port": 22}],
            access_addresses=["test"],
            allocations=[
                {
                    "id": "group",
                    "manufacturer": "test",
                    "accelerators": [
                        {"id": card, "index": i, "mode": 1}
                        for i, card in enumerate(("b", "a"))
                    ],
                }
            ],
        ),
    )
    # Stand in for server-owned launch identity, never user-supplied spec fields.
    object.__setattr__(row, "environment_id", ENVIRONMENT)
    object.__setattr__(row, "run_id", RUN_ID)
    return row


def quiet(run, end=NOW):
    return (
        Compute(run, end - MINUTE, end, {"a": 0, "b": 0}, 0, 0, 0, True, False),
        Access(run, end - MINUTE, end, covered=True),
    )


async def idle_engine(owner_principal_id=11):
    from sqlalchemy.ext.asyncio import create_async_engine
    from sqlmodel.ext.asyncio.session import AsyncSession
    from gpustack.schemas.gpu_instances import GPUInstanceIdleRecord

    engine = create_async_engine("sqlite+aiosqlite://")
    async with engine.begin() as conn:
        await conn.run_sync(GPUInstance.__table__.create)
        await conn.run_sync(GPUInstanceIdleRecord.__table__.create)
    async with AsyncSession(engine) as session:
        session.add(instance(owner_principal_id))
        await session.commit()
    return engine
