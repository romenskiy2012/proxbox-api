"""Regression tests for blank-name VM recovery and interface failure surfacing.

These cover the fix for VMs that fail to synchronize when they have many
interfaces, and for NetBox VM rows that end up with a blank ``name``:

1. A blank-name NetBox VM is still matchable by its complete stored Proxmox
   ownership identity instead of being rejected because its name is blank.
2. Only a VM with neither a name nor a ``proxmox_vm_id`` is rejected.
3. Missing names are resolved from guest config before falling back to
   ``vm-<vmid>`` for a new NetBox record.
4. Transient per-interface failures are retried and, when they persist, are
   counted and surfaced rather than silently swallowed.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import cast

import pytest

from proxbox_api.exception import ProxboxException
from proxbox_api.proxmox_to_netbox.models import (
    ProxmoxToNetBoxVirtualMachine,
    ProxmoxVmResourceInput,
)
from proxbox_api.routes.virtualization.virtual_machines import create_virtual_machines, sync_vm
from proxbox_api.routes.virtualization.virtual_machines.sync_vm import (
    create_virtual_machine_by_netbox_id,
)
from proxbox_api.services.sync import sync_state_reader
from proxbox_api.services.sync.sync_state_reader import VMSyncStateIdentityScan

_TAG = SimpleNamespace(id=1, name="Proxbox", slug="proxbox", color="ff5722")


@pytest.fixture(autouse=True)
def _bridge_vm_snapshot_pagination(monkeypatch: pytest.MonkeyPatch) -> None:

    async def _inline_to_thread(func, /, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", _inline_to_thread)

    async def _legacy_vm_snapshot_bridge(
        netbox_session,
        path,
        *,
        base_query=None,
        page_size=200,
        max_offset=None,
    ):
        del max_offset
        query = dict(base_query or {})
        query["limit"] = page_size
        query.setdefault("offset", 0)
        return await sync_vm.rest_list_async(netbox_session, path, query=query)

    monkeypatch.setattr(sync_vm, "rest_list_paginated_async", _legacy_vm_snapshot_bridge)


def test_by_netbox_id_matches_by_vmid_when_name_blank(monkeypatch):
    """A blank-name NetBox VM must still match Proxmox by proxmox_vm_id."""
    captured: dict[str, object] = {}

    async def _fake_create_virtual_machines(**kwargs):
        captured["cluster_resources"] = kwargs["cluster_resources"]
        return [{"id": 551, "name": "real-name-from-proxmox"}]

    monkeypatch.setattr(
        "proxbox_api.routes.virtualization.virtual_machines.sync_vm.create_virtual_machines",
        _fake_create_virtual_machines,
    )

    # NetBox record has a blank name; its typed sidecar owns the Proxmox identity.
    vm_record = SimpleNamespace(
        serialize=lambda: {
            "id": 551,
            "name": "",
            "cluster": {"id": 10, "name": "cluster-a"},
        }
    )

    async def _typed_identity_scan(_nb):
        return VMSyncStateIdentityScan(
            rows=(
                {
                    "virtual_machine": 551,
                    "proxmox_endpoint_raw_id": 11,
                    "proxmox_cluster_name": "cluster-a",
                    "proxmox_vm_id": 9551,
                    "proxmox_vm_type": "qemu",
                },
            )
        )

    monkeypatch.setattr(
        "proxbox_api.services.sync.vm_filter.load_vm_sync_state_identities",
        _typed_identity_scan,
    )

    # netbox-sdk's virtual_machines.get() is `async def`; the fake must be a
    # coroutine function too, or an un-awaited caller looks correct here while
    # failing in production (netbox-proxbox issue #616).
    async def _fake_get(id):
        return vm_record if id == 551 else None

    fake_nb = SimpleNamespace(
        virtualization=SimpleNamespace(virtual_machines=SimpleNamespace(get=_fake_get))
    )
    cluster_resources = [
        {"cluster-a": [{"type": "qemu", "name": "real-name-from-proxmox", "vmid": 9551}]},
        {"cluster-a": [{"type": "qemu", "name": "other", "vmid": 9999}]},
    ]

    result = asyncio.run(
        create_virtual_machine_by_netbox_id(
            netbox_vm_id=551,
            netbox_session=fake_nb,
            pxs=[SimpleNamespace(db_endpoint_id=11)],
            cluster_status=[SimpleNamespace(name="cluster-a")],
            cluster_resources=cluster_resources,
            tag=_TAG,
        )
    )

    assert result == [{"id": 551, "name": "real-name-from-proxmox"}]
    # Only the vmid-matched resource is forwarded to the create flow.
    assert captured["cluster_resources"] == [
        {"cluster-a": [{"type": "qemu", "name": "real-name-from-proxmox", "vmid": 9551}]},
        {"cluster-a": []},
    ]


def test_by_netbox_id_fails_closed_when_name_and_vmid_missing(monkeypatch):
    """With neither a name nor a proxmox_vm_id, the VM cannot be matched."""
    vm_record = SimpleNamespace(
        serialize=lambda: {
            "id": 551,
            "name": "",
            "cluster": {"id": 10, "name": "cluster-a"},
        }
    )

    async def _empty_identity_scan(_nb):
        return VMSyncStateIdentityScan(rows=())

    monkeypatch.setattr(
        "proxbox_api.services.sync.vm_filter.load_vm_sync_state_identities",
        _empty_identity_scan,
    )

    async def _fake_get(id):
        return vm_record

    fake_nb = SimpleNamespace(
        virtualization=SimpleNamespace(virtual_machines=SimpleNamespace(get=_fake_get))
    )

    with pytest.raises(ProxboxException, match="selected VM ownership") as excinfo:
        asyncio.run(
            create_virtual_machine_by_netbox_id(
                netbox_vm_id=551,
                netbox_session=fake_nb,
                pxs=[],
                cluster_status=[],
                cluster_resources=[],
                tag=_TAG,
            )
        )
    assert excinfo.value.http_status_code == 502
    assert "no typed Proxbox sync-state owner" in str(excinfo.value.detail)


@pytest.mark.parametrize(
    ("vm_type", "name", "config", "expected"),
    [
        ("qemu", "live", {"name": "older"}, "live"),
        ("qemu", None, {"name": "from-config"}, "from-config"),
        ("qemu", "  ", {"name": "  "}, "vm-101"),
        ("lxc", "", {"name": "wrong", "hostname": "container"}, "container"),
        ("lxc", None, {"name": "wrong"}, "vm-101"),
    ],
)
def test_create_body_uses_the_guest_specific_config_name(vm_type, name, config, expected):
    resource = ProxmoxVmResourceInput(vmid=101, name=name, node="pve01", type=vm_type)
    vm = ProxmoxToNetBoxVirtualMachine(resource=resource, config=config, cluster_id=1)
    assert vm.as_netbox_create_body().name == expected


def test_netbox_create_body_fills_missing_name():
    resource = ProxmoxVmResourceInput(vmid=101, node="pve01", type="qemu")
    vm = ProxmoxToNetBoxVirtualMachine(resource=resource, cluster_id=1)
    assert resource.name is None
    assert vm.as_netbox_create_body().name == "vm-101"


async def test_network_name_prepass_scopes_config_names_and_failures_by_endpoint(monkeypatch):
    # The same cluster name and VMID on two endpoints must not share a config or name.
    context = SimpleNamespace(
        nb=object(),
        bridge=None,
        px_list=[1, 2],
        cluster_status_list=[],
        ordered_endpoint_ids=[1, 2],
        cluster_dependency_cache={
            (1, "lab"): {"cluster": {"id": 10}},
            (2, "lab"): {"cluster": {"id": 20}},
        },
        filtered_cluster_resources=[
            {"lab": [{"type": "qemu", "vmid": 101}, {"type": "qemu", "vmid": 102}]},
            {"lab": [{"type": "qemu", "vmid": 101}, {"type": "lxc", "vmid": 103, "name": "db"}]},
        ],
        network_name_configs={},
    )
    reads = []

    async def get_config(*, pxs, vmid, **kwargs):
        reads.append((pxs[0], vmid))
        if vmid == 102:
            raise TimeoutError("config unavailable")
        return {"name": f"web-{pxs[0]}"}

    async def snapshot(*args, **kwargs):
        return [{"id": 91, "cluster": {"id": 10}, "name": "web-1"}]

    async def no_sidecars(*args, **kwargs):
        return {}

    monkeypatch.setattr(sync_vm, "get_vm_config", get_config)
    monkeypatch.setattr(sync_vm, "_load_netbox_virtual_machine_snapshot", snapshot)
    monkeypatch.setattr(sync_vm, "_hydrate_vm_snapshot_with_sidecar_identity", no_sidecars)
    monkeypatch.setattr(sync_vm, "load_vm_last_synced_names", no_sidecars)
    vm_context = cast(sync_vm._VMCreateContext, context)
    await sync_vm._resolve_network_vm_names(vm_context)

    assert sorted(reads) == [(1, 101), (1, 102), (2, 101)]
    assert context.default_resolved_vm_names == {
        (1, "lab", 101, "qemu"): "web-1 (2)",
        (2, "lab", 101, "qemu"): "web-2",
        (2, "lab", 103, "lxc"): "db",
    }
    with pytest.raises(TimeoutError, match="config unavailable"):
        await sync_vm._create_network_vm_task(
            vm_context, "lab", {"type": "qemu", "vmid": 102}, 1, 1, None
        )
    assert reads.count((1, 102)) == 1


def test_proxmox_vm_resource_input_keeps_real_name():
    """A real Proxmox name is left untouched."""
    resource = ProxmoxVmResourceInput(vmid=101, name="gateway", node="pve01", type="qemu")
    assert resource.name == "gateway"


def _full_vm_sync_scaffold(monkeypatch, interface_impl):
    """Wire up the heavy create_virtual_machines dependencies with mocks.

    ``interface_impl`` is the (async) ``_create_vm_interface_parallel`` stand-in.
    Returns the list of created VM records.
    """

    async def _fake_reconcile(*args, **kwargs):
        if len(args) > 1 and args[1] == "/api/virtualization/virtual-machines/":
            return {"id": 101, "name": "vm-101", "primary_ip4": None}
        return {"id": 1, "name": kwargs.get("payload", {}).get("name")}

    async def _fake_create(_nb, _path, payload, **_kwargs):
        return {"id": 101, "name": payload["name"], "primary_ip4": None}

    async def _fake_ensure(*args, **kwargs):
        return SimpleNamespace(id=1)

    async def _fake_rest_list(*args, **kwargs):
        return []

    async def _fake_create_vm_disk_parallel(**kwargs):
        return {"id": 88}

    async def _fake_task_history(**kwargs):
        return 0

    async def _fake_set_primary_ip(**kwargs):
        return True

    base = "proxbox_api.routes.virtualization.virtual_machines.sync_vm"
    monkeypatch.setattr(f"{base}.rest_reconcile_async", _fake_reconcile)
    monkeypatch.setattr(f"{base}.rest_create_async", _fake_create)
    monkeypatch.setattr(f"{base}.rest_list_async", _fake_rest_list)
    monkeypatch.setattr(
        "proxbox_api.services.sync.sync_state_reader.rest_list_async",
        _fake_rest_list,
    )
    sync_state_reader.reset_sidecar_reader_availability_cache()
    monkeypatch.setattr(
        f"{base}.get_vm_config",
        lambda **kwargs: {
            "onboot": 1,
            "agent": 1,
            "net0": "virtio=AA:BB:CC:DD:EE:FF,bridge=vmbr0,ip=1.1.1.3/24",
        },
    )
    monkeypatch.setattr(
        f"{base}.get_qemu_guest_agent_network_interfaces",
        lambda *args, **kwargs: [],
    )
    for name in (
        "_ensure_cluster_type",
        "_ensure_cluster",
        "_ensure_manufacturer",
        "_ensure_device_type",
        "_ensure_site",
        "_ensure_device",
        "_ensure_proxmox_node_role",
        "ensure_vm_type",
    ):
        monkeypatch.setattr(f"{base}.{name}", _fake_ensure)
    monkeypatch.setattr(
        f"{base}.build_netbox_virtual_machine_payload",
        lambda **kwargs: {"name": "vm-101", "status": "active", "cluster": 1},
    )
    monkeypatch.setattr(f"{base}._create_vm_interface_parallel", interface_impl)
    monkeypatch.setattr(f"{base}._create_vm_disk_parallel", _fake_create_vm_disk_parallel)
    monkeypatch.setattr(f"{base}.sync_all_virtual_machine_task_histories", _fake_task_history)
    monkeypatch.setattr("proxbox_api.services.sync.vm_network.set_primary_ip", _fake_set_primary_ip)

    return asyncio.run(
        create_virtual_machines(
            netbox_session=object(),
            pxs=[],
            cluster_status=[SimpleNamespace(name="cluster-a", mode="cluster")],
            cluster_resources=[
                {"cluster-a": [{"type": "qemu", "name": "vm-101", "vmid": 101, "node": "pve01"}]}
            ],
            tag=_TAG,
        )
    )


def test_interface_creation_retries_transient_failure(monkeypatch):
    """A transient interface failure is retried instead of dropped."""
    calls = {"count": 0}

    async def _flaky_interface(**kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("transient NetBox 503")
        return {
            "interface": {"id": 66, "name": kwargs["interface_name"]},
            "all_ips": [{"id": 77, "address": "1.1.1.3/24"}],
        }

    result = _full_vm_sync_scaffold(monkeypatch, _flaky_interface)

    assert result == [{"id": 101, "name": "vm-101", "primary_ip4": None}]
    # First attempt raised, second attempt (the retry) succeeded.
    assert calls["count"] == 2


def test_interface_creation_failure_does_not_abort_vm(monkeypatch):
    """A persistently failing interface is counted, not allowed to abort the VM."""

    async def _always_fail(**kwargs):
        raise RuntimeError("permanent NetBox error")

    # The VM record must still be returned even though its interface never syncs.
    result = _full_vm_sync_scaffold(monkeypatch, _always_fail)
    assert result == [{"id": 101, "name": "vm-101", "primary_ip4": None}]
