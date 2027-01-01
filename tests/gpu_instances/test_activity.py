import json
from dataclasses import replace
from datetime import timedelta

import pytest

from gpustack.gpu_instances.activity import OperatorMetrics, current_run, merge_activity
from tests.fixtures.gpu_instance_activity import MINUTE, NOW, instance, quiet

RUN = current_run(instance(), "pod")
COMPUTE, ACCESS = quiet(RUN)


@pytest.mark.parametrize(
    "change",
    [
        {"gpu": {"a": 0.1, "b": 0}},
        {"gpu": {"a": 0, "b": 100}},
        {"cpu": 0.01},
        {"read_bytes": 1},
        {"write_bytes": 1},
    ],
)
def test_any_device_compilation_loading_or_checkpoint_protects_instance(change):
    result = merge_activity(RUN, NOW, replace(COMPUTE, **change), ACCESS)
    assert result.state == "active" and result.complete
    assert result.last_active_at == NOW


def test_keepalives_and_residency_are_not_progress_and_coverage_intersects():
    access = replace(ACCESS, start=NOW - MINUTE / 2)
    result = merge_activity(RUN, NOW, COMPUTE, access)
    assert result.state == "quiet" and result.last_active_at is None
    assert (result.covered_from, result.covered_until) == (access.start, NOW)
    access = replace(access, last_input_at=NOW - MINUTE / 4, last_transfer_at=NOW)
    assert merge_activity(RUN, NOW, COMPUTE, access).last_active_at == NOW


@pytest.mark.parametrize(
    "change",
    [
        {"cpu": None},
        {"read_bytes": -1},
        {"write_bytes": False},
        {"gpu": None},
        {"gpu": {"a": 0}},
        {"gpu": {"a": 0, "c": 0}},
        {"gpu": {"a": None, "b": 0}},
        {"gpu": {"a": 0, "b": float("nan")}},
        {"blocked": True},
        {"blocked": None},
        {"attributed": False, "cpu": 1},
        {"end": NOW + MINUTE},
        {"end": NOW.replace(tzinfo=None)},
        {"start": NOW - MINUTE * 4},
        {"start": NOW},
        {"start": NOW - MINUTE * 5, "end": NOW - MINUTE * 4, "cpu": 1},
    ],
)
def test_unreliable_compute_is_not_zero(change):
    result = merge_activity(RUN, NOW, replace(COMPUTE, **change), ACCESS)
    assert result.state == "unknown" and not result.complete
    assert result.covered_until is None


@pytest.mark.parametrize(
    "identity",
    [
        {"pod_uid": "old"},
        {"run_id": "a" * 32},
        {"environment_id": "b" * 32},
        {"owner_principal_id": 8},
        {"creator_id": 12},
        {"instance_id": 2},
    ],
)
def test_other_launch_or_owner_cannot_supply_coverage_or_progress(identity):
    other = RUN.model_copy(update=identity)
    result = merge_activity(
        RUN,
        NOW,
        replace(COMPUTE, run=other, cpu=1),
        replace(ACCESS, run=other, last_input_at=NOW),
    )
    assert result.state == "unknown"
    assert result.missing == ("access.identity", "compute.identity")


def test_progress_and_missing_are_independent():
    partial = merge_activity(RUN, NOW, replace(COMPUTE, gpu={"b": 1}))
    assert partial.state == "active" and not partial.complete
    assert "devices" in partial.missing and "access.missing" in partial.missing
    access = replace(ACCESS, last_input_at=NOW, covered=False)
    assert merge_activity(RUN, NOW, None, access).last_active_at == NOW
    assert merge_activity(RUN, NOW, COMPUTE).state == "unknown"


def test_unverified_direct_access_and_disjoint_samples_cannot_prove_quiet():
    for change in ({"port": 8888}, {"name": "JUPYTER"}, {"access_params": {"x": "y"}}):
        row = instance()
        row.spec.ports[0] = row.spec.ports[0].model_copy(update=change)
        run = current_run(row, "pod")
        assert merge_activity(run, NOW, *quiet(run)).state == "unknown"
    for access in [
        replace(ACCESS, covered=False),
        replace(ACCESS, last_input_at=NOW + timedelta(seconds=1)),
        replace(ACCESS, start=NOW - 2 * MINUTE, end=NOW - MINUTE),
    ]:
        assert merge_activity(RUN, NOW, COMPUTE, access).state == "unknown"


def test_identity_must_come_from_a_ready_launch_and_exact_physical_allocation():
    assert RUN.devices == ("a", "b")
    assert current_run(instance(), "") is None
    row = instance()
    object.__setattr__(row, "run_id", None)
    assert current_run(row, "pod") is None
    row = instance()
    row.status.allocations[0].accelerators[0].id = "a"
    assert current_run(row, "pod") is None
    row.status.allocations[0].accelerators.pop()
    assert current_run(row, "pod") is None
    row = instance()
    row.status.allocations[0].accelerators[0].mode = 0
    assert current_run(row, "pod") is None
    row = instance()
    row.status.phase = "Stopped"
    assert current_run(row, "pod") is None


def test_operator_cpu_needs_attribution_and_does_not_supply_io_or_gpu_coverage():
    cpu = {
        "state": "measured",
        "from": (NOW - MINUTE).isoformat(),
        "at": NOW.isoformat(),
        "delta": 1,
    }
    data = dict(podUID="pod", nodeName="node", expectedCards=2, cpuCoreNanoSeconds=cpu)
    tags = {"worker.gpustack.ai/activity-v1": json.dumps(data)}
    sample = OperatorMetrics(RUN, "cr", dict(uid="cr", annotations=tags))
    assert merge_activity(RUN, NOW, sample).last_active_at is None
    trusted = replace(sample, attributed=True)
    activity = merge_activity(RUN, NOW, trusted, ACCESS)
    assert activity.last_active_at == NOW and not activity.complete
    assert {"read", "write", "gpu.coverage"} <= set(activity.missing)
    assert merge_activity(RUN, NOW, replace(trusted, metadata={})).state == "unknown"
