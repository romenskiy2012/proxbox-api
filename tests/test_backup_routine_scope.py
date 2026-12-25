"""Stale detection needs a complete inventory for one unambiguous endpoint."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from proxbox_api.netbox_rest import RestRecord
from proxbox_api.services.sync import backup_routines as routines


def _session(name, jobs, **fields):
    fields.setdefault("domain", f"{name}.example")
    get = (
        AsyncMock(side_effect=jobs) if isinstance(jobs, Exception) else AsyncMock(return_value=jobs)
    )
    cluster = SimpleNamespace(backup=SimpleNamespace(get=get))
    return SimpleNamespace(name=name, session=SimpleNamespace(cluster=cluster), **fields)


def _active(pk, endpoint, job_id):
    return RestRecord(
        object(),
        "/api/plugins/proxbox/backup-routines/",
        {"id": pk, "endpoint": {"id": endpoint}, "job_id": job_id, "status": "active"},
    )


@pytest.fixture
def netbox(monkeypatch):
    # Return both clusters even when the client requests only one.
    api = SimpleNamespace(
        endpoints=AsyncMock(
            return_value=[
                {"id": 9, "name": "a", "domain": "a.example"},
                {"id": 16, "name": "b", "domain": "b.example"},
            ]
        ),
        list_jobs=AsyncMock(return_value=[_active(1, 9, "daily"), _active(2, 16, "daily")]),
        reconcile=AsyncMock(return_value=SimpleNamespace(created=0, updated=1, failed=0)),
        patch=AsyncMock(),
    )
    monkeypatch.setattr("proxbox_api.services.sync.cluster_links.rest_list_async", api.endpoints)
    monkeypatch.setattr(routines, "rest_list_async", api.endpoints)
    monkeypatch.setattr(routines, "rest_list_paginated_async", api.list_jobs)
    monkeypatch.setattr(routines, "rest_bulk_reconcile_async", api.reconcile)
    monkeypatch.setattr(routines, "rest_bulk_patch_async", api.patch)
    return api


async def test_empty_inventory_retires_only_its_own_jobs(netbox):
    result = await routines.sync_all_backup_routines(object(), [_session("a", [])])

    assert result == {"created": 0, "updated": 0, "stale": 1, "errors": 0}
    netbox.reconcile.assert_not_awaited()
    assert netbox.list_jobs.await_args.kwargs["base_query"] == {"endpoint": 9, "status": "active"}
    assert netbox.patch.await_args.args[2] == [{"id": 1, "status": "stale"}]


async def test_same_job_id_on_another_endpoint_does_not_hide_a_removal(netbox):
    sessions = [_session("a", []), _session("b", [{"id": "daily"}])]
    result = await routines.sync_all_backup_routines(object(), sessions)

    assert result == {"created": 0, "updated": 1, "stale": 1, "errors": 0}
    assert netbox.reconcile.await_args.kwargs["base_query"] == {"endpoint": 16}
    netbox.patch.assert_awaited_once()
    assert netbox.patch.await_args.args[2] == [{"id": 1, "status": "stale"}]


@pytest.mark.parametrize("jobs", [TimeoutError(), None, {}, [None], [{}], [{"id": " "}]])
async def test_invalid_inventory_does_not_prevent_other_endpoint_cleanup(netbox, jobs):
    sessions = [_session("a", jobs), _session("b", [])]
    result = await routines.sync_all_backup_routines(object(), sessions)

    assert result == {"created": 0, "updated": 0, "stale": 1, "errors": 1}
    netbox.list_jobs.assert_awaited_once()
    assert netbox.patch.await_args.args[2] == [{"id": 2, "status": "stale"}]


@pytest.mark.parametrize("bad_job", [{}, {"id": "weekly"}, {"id": "bad", "prune-backups": 1}])
async def test_partial_inventory_keeps_valid_upserts_but_suppresses_stale(netbox, bad_job):
    session = _session("a", [{"id": "weekly"}, bad_job])
    result = await routines.sync_all_backup_routines(object(), [session])

    assert result == {"created": 0, "updated": 1, "stale": 0, "errors": 1}
    assert [p["job_id"] for p in netbox.reconcile.await_args.kwargs["payloads"]] == ["weekly"]
    netbox.list_jobs.assert_not_awaited()
    netbox.patch.assert_not_awaited()


@pytest.mark.parametrize(
    "failure", [TimeoutError(), SimpleNamespace(created=0, updated=0, failed=1)]
)
async def test_reconcile_failure_blocks_only_the_failed_endpoint(netbox, failure):
    netbox.reconcile.side_effect = [failure]
    sessions = [_session("a", [{"id": "weekly"}]), _session("b", [])]
    result = await routines.sync_all_backup_routines(object(), sessions)

    assert result["errors"] == result["stale"] == 1
    netbox.list_jobs.assert_awaited_once()
    assert netbox.patch.await_args.args[2] == [{"id": 2, "status": "stale"}]


async def test_stale_patch_error_is_reported_and_next_endpoint_still_runs(netbox):
    netbox.patch.side_effect = [TimeoutError(), []]
    bridge = AsyncMock()
    result = await routines.sync_all_backup_routines(
        object(), [_session("a", []), _session("b", [])], bridge=bridge
    )

    assert result["errors"] == result["stale"] == 1
    assert netbox.patch.await_count == 2
    assert bridge.emit_phase_summary.await_args.kwargs["failed"] == 1
    bridge.emit_error_detail.assert_awaited_once()


async def test_duplicate_sessions_cannot_retire_each_others_jobs(netbox):
    sessions = [_session("a", []), _session("a", [{"id": "daily"}])]
    result = await routines.sync_all_backup_routines(object(), sessions)

    assert result["errors"] == 1
    netbox.reconcile.assert_not_awaited()
    netbox.list_jobs.assert_not_awaited()


@pytest.mark.parametrize(
    "endpoints",
    [
        [{"id": 9, "name": "unrelated"}],
        [{"id": 9, "domain": "a.example"}, {"id": 16, "domain": "a.example"}],
        [{"id": 9, "name": "a"}, {"id": 16, "ip_address": {"address": "192.0.2.1/24"}}],
    ],
)
async def test_unmatched_or_conflicting_endpoint_identity_is_not_authoritative(netbox, endpoints):
    netbox.endpoints.return_value = endpoints
    session = _session("a", [])
    result = await routines.sync_all_backup_routines(object(), [session])

    assert result["errors"] == 1
    netbox.list_jobs.assert_not_awaited()
    netbox.patch.assert_not_awaited()


@pytest.mark.parametrize("jobs", [[], [{"id": "other"}]])
@pytest.mark.parametrize(
    "endpoint",
    [
        {"domain": "b.example"},
        {"domain": "a.example", "port": 8443},
        {"domain": "a.example", "enabled": False},
        {},
    ],
)
async def test_same_display_name_cannot_authorize_backup_writes(netbox, jobs, endpoint):
    netbox.endpoints.return_value = [{"id": 9, "name": "pve", **endpoint}]
    session = _session("pve", jobs, domain="a.example", http_port=8006, endpoint_source="db")
    result = await routines.sync_all_backup_routines(object(), [session])

    assert result == {"created": 0, "updated": 0, "stale": 0, "errors": 1}
    netbox.reconcile.assert_not_awaited()
    netbox.list_jobs.assert_not_awaited()
    netbox.patch.assert_not_awaited()


async def test_other_sync_services_can_still_use_single_endpoint_fallback(netbox):
    netbox.endpoints.return_value = [{"id": 9, "name": "unrelated"}]
    assert await routines._get_netbox_endpoint_id(object(), _session("a", [])) == 9


async def test_reconcile_reactivates_only_the_returning_job(netbox, monkeypatch):
    from proxbox_api import netbox_rest

    # Exercise the actual bulk lookup, including a foreign job with the same ID.
    rows = [
        RestRecord(
            object(),
            "/api/plugins/proxbox/backup-routines/",
            {"id": pk, "endpoint": {"id": ep}, "job_id": "daily", "status": {"value": "stale"}},
        )
        for pk, ep in [(1, 9), (2, 16)]
    ]
    patch = AsyncMock(return_value=[rows[1]])
    monkeypatch.setattr(
        routines, "rest_bulk_reconcile_async", netbox_rest.rest_bulk_reconcile_async
    )
    monkeypatch.setattr(netbox_rest, "rest_list_paginated_async", AsyncMock(return_value=rows))
    monkeypatch.setattr(netbox_rest, "rest_bulk_patch_async", patch)

    result = await routines.sync_all_backup_routines(object(), [_session("b", [{"id": "daily"}])])

    assert result == {"created": 0, "updated": 1, "stale": 0, "errors": 0}
    patch.assert_awaited_once()
    assert patch.await_args is not None
    assert [(row["id"], row["status"]) for row in patch.await_args.args[2]] == [(2, "active")]
    netbox.patch.assert_not_awaited()


@pytest.mark.parametrize("dry_run", [True, False])
async def test_individual_job_also_rejects_a_foreign_host(netbox, monkeypatch, dry_run):
    from proxbox_api.services.sync.individual import backup_routine_sync

    netbox.endpoints.return_value = [{"id": 9, "name": "pve", "domain": "b.example"}]
    session = _session("pve", [{"id": "daily"}], domain="a.example", http_port=8006)
    lookup = AsyncMock(return_value=[])
    reconcile = AsyncMock()
    monkeypatch.setattr(backup_routine_sync, "rest_list_async", lookup)
    monkeypatch.setattr(backup_routine_sync, "rest_reconcile_async", reconcile)

    result = await backup_routine_sync.sync_backup_routine_individual(
        object(), session, SimpleNamespace(id=1, name="Proxbox", slug="proxbox"), "daily", dry_run
    )

    lookup.assert_not_awaited()
    reconcile.assert_not_awaited()
    assert result["action"] == "error"
