"""Staged VM interface and IP sync must agree on the NetBox interface ID."""

import json
from datetime import datetime, timezone
from itertools import product
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from netbox_sdk.client import ApiResponse

from proxbox_api import netbox_rest
from proxbox_api.routes.virtualization.virtual_machines import sync_vm
from proxbox_api.services.sync import mac_address, network

MAC = "aa:bb:cc:dd:ee:ff"
IP = "192.0.2.10/24"
QEMU_MODELS = ("virtio", "e1000", "e1000e", "vmxnet3", "rtl8139")


def _stage(monkeypatch, rows, *, agent=False, strategy="legacy_rename", use_names=True):
    guest: list[dict[str, object]] = []
    config = f"hwaddr={MAC.upper()},bridge=vmbr0,ip={IP}"
    if agent:
        config = f"virtio={MAC.upper()},bridge=vmbr0"
        guest.append(
            {
                "name": "ens18",
                "mac_address": MAC,
                "ip_addresses": [
                    {"ip_address": "192.0.2.10", "prefix": 24, "ip_address_type": "ipv4"}
                ],
            }
        )
    source = SimpleNamespace(
        netbox_vm={"id": 11},
        resource_node="pve-a",
        endpoint_id=7,
        cluster_name="example",
        vm_name="example-vm",
        vm_dns_name=None,
        vm_config={"net0": config},
        guest_agent_interfaces=guest,
        guest_by_name={entry["name"]: entry for entry in guest},
        guest_by_mac=sync_vm.build_guest_mac_index(guest),
    )
    context = SimpleNamespace(
        nb=object(),
        tag_refs=[],
        websocket=None,
        use_websocket=False,
        use_guest_agent_interface_name=use_names,
        normalized_interface_strategy=strategy,
        ignore_ipv6_link_local_addresses=True,
        primary_ip_preference="ipv4",
        now=datetime.now(timezone.utc),
    )
    fetch = AsyncMock(return_value=rows)
    if rows is not None:
        monkeypatch.setattr(netbox_rest, "rest_list_async", fetch)
    return context, source, fetch


@pytest.mark.parametrize("agent", [True, False])
async def test_existing_guest_nic_keeps_name_and_ip_owner(monkeypatch, agent):
    nic = {
        "id": 42,
        "virtual_machine": {"id": 11},
        "name": "ens18",
        "primary_mac_address": {"mac_address": MAC.replace(":", "-")},
    }
    context, source, fetch = _stage(monkeypatch, [nic], agent=agent)
    payloads, metadata = await sync_vm._build_vm_interface_payloads(context, source)
    assert [row["name"] for row in payloads] == ["ens18"]
    assert list(metadata) == ["11:ens18"]
    assert fetch.await_count == 1

    ips, primary, info = await sync_vm._collect_vm_ip_networks(context, source)
    assert [ip["assigned_object_id"] for ip in ips] == [42]
    assert primary[0]["address"] == IP
    assert info[(IP, 42)]["interface_id"] == 42
    assert info[(IP, 42)]["interface_name"] == "ens18"
    assert fetch.await_args.kwargs["query"]["virtual_machine_id"] == 11


async def test_silent_qemu_agent_preserves_interface_without_inventing_ips(monkeypatch):
    nic = {
        "id": 42,
        "virtual_machine": {"id": 11},
        "name": "ens18",
        "mac_address": MAC,
        "enabled": True,
        "tags": [],
    }

    async def request(method, path, *, query=None, **kwargs):
        assert method == "GET"
        assert path == "/api/virtualization/interfaces/"
        body = {"count": 1, "next": None, "previous": None, "results": [nic]}
        return ApiResponse(status=200, text=json.dumps(body))

    context, source, _ = _stage(monkeypatch, None)
    context.nb = SimpleNamespace(client=SimpleNamespace(request=request))
    source.vm_config["net0"] = f"virtio={MAC},bridge=vmbr0"
    monkeypatch.setattr(network, "_write_vm_interface_sidecars_for_bulk_result", AsyncMock())
    payloads, _ = await sync_vm._build_vm_interface_payloads(context, source)
    _, ids = await network.bulk_reconcile_vm_interfaces(context.nb, payloads)
    assert ids == {("ens18", 11): 42}
    assert await sync_vm._collect_vm_ip_networks(context, source) == ([], [], {})


async def test_failed_inventory_read_does_not_plan_a_new_slot(monkeypatch):
    context, source, fetch = _stage(monkeypatch, [])
    fetch.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        await sync_vm._build_vm_interface_payloads(context, source)


@pytest.mark.parametrize("strategy,use_names", [("guest_os_model", True), ("legacy_rename", False)])
async def test_config_naming_does_not_adopt_guest_name(monkeypatch, strategy, use_names):
    nic = {"id": 42, "virtual_machine": 11, "name": "ens18", "mac_address": MAC}
    context, source, fetch = _stage(monkeypatch, [nic], strategy=strategy, use_names=use_names)
    payloads, _ = await sync_vm._build_vm_interface_payloads(context, source)
    assert [row["name"] for row in payloads] == ["net0"]
    fetch.assert_not_awaited()
    ips, _, _ = await sync_vm._collect_vm_ip_networks(context, source)
    assert ips == []


async def test_ip_stage_finds_config_slot_when_guest_name_is_missing(monkeypatch):
    nic = {"id": 42, "virtual_machine": 11, "name": "net0", "mac_address": MAC}
    context, source, _ = _stage(monkeypatch, [nic], agent=True)
    ips, _, info = await sync_vm._collect_vm_ip_networks(context, source)
    assert [ip["assigned_object_id"] for ip in ips] == [42]
    assert info[(IP, 42)]["interface_name"] == "net0"


@pytest.mark.parametrize("name", ["net0", "ens18"])
async def test_exact_name_precedes_mac(monkeypatch, name):
    rows = [
        {"id": 42, "virtual_machine": 11, "name": name, "mac_address": MAC},
        {"id": 43, "virtual_machine": 11, "name": "other", "mac_address": MAC},
    ]
    context, source, _ = _stage(monkeypatch, rows, agent=name == "ens18")
    payloads, _ = await sync_vm._build_vm_interface_payloads(context, source)
    assert [row["name"] for row in payloads] == [name]
    ips, _, _ = await sync_vm._collect_vm_ip_networks(context, source)
    assert [ip["assigned_object_id"] for ip in ips] == [42]


@pytest.mark.parametrize(
    "rows",
    [
        [{"id": 42, "virtual_machine": 12, "name": "ens18", "mac_address": MAC}],
        [{"id": 42, "virtual_machine": {"id": 12}, "name": "net0", "mac_address": MAC}],
        [
            {"id": 42, "virtual_machine": 11, "name": "ens18", "mac_address": MAC},
            {"id": 43, "virtual_machine": 11, "name": "ens19", "mac_address": MAC.upper()},
        ],
    ],
    ids=["foreign-mac", "foreign-name", "ambiguous"],
)
async def test_no_guess_for_foreign_or_ambiguous_macs(monkeypatch, rows):
    context, source, _ = _stage(monkeypatch, rows)
    payloads, _ = await sync_vm._build_vm_interface_payloads(context, source)
    assert [row["name"] for row in payloads] == ["net0"]
    ips, _, _ = await sync_vm._collect_vm_ip_networks(context, source)
    assert ips == []


async def test_ip_alias_does_not_override_conflicting_mac(monkeypatch):
    nic = {"id": 42, "virtual_machine": 11, "name": "net0", "mac_address": "aa:bb:cc:dd:ee:01"}
    context, source, _ = _stage(monkeypatch, [nic], agent=True)
    ips, _, _ = await sync_vm._collect_vm_ip_networks(context, source)
    assert ips == []


async def test_multiple_nics_share_one_scoped_lookup_per_stage(monkeypatch):
    second_mac = "aa:bb:cc:dd:ee:01"
    rows = [
        {"id": 42, "virtual_machine": 11, "name": "ens18", "mac_address": MAC},
        {"id": 43, "virtual_machine": 11, "name": "ens19", "mac_address": second_mac},
    ]
    context, source, fetch = _stage(monkeypatch, rows)
    source.vm_config["net1"] = f"hwaddr={second_mac},ip=192.0.2.11/24"
    payloads, _ = await sync_vm._build_vm_interface_payloads(context, source)
    assert [row["name"] for row in payloads] == ["ens18", "ens19"]
    assert fetch.await_count == 1
    ips, _, _ = await sync_vm._collect_vm_ip_networks(context, source)
    assert [ip["assigned_object_id"] for ip in ips] == [42, 43]
    assert fetch.await_count == 2


async def test_explicit_guest_slot_name_wins_over_existing_mac(monkeypatch):
    nic = {"id": 42, "virtual_machine": 11, "name": "ens18", "mac_address": MAC}
    context, source, fetch = _stage(monkeypatch, [nic], agent=True)
    source.guest_agent_interfaces[0]["name"] = "net0"
    payloads, _ = await sync_vm._build_vm_interface_payloads(context, source)
    assert [row["name"] for row in payloads] == ["net0"]
    fetch.assert_not_awaited()


async def test_distinct_slots_do_not_claim_one_interface(monkeypatch):
    nic = {"id": 42, "virtual_machine": 11, "name": "ens18", "mac_address": MAC}
    context, source, fetch = _stage(monkeypatch, [nic])
    source.vm_config["net1"] = f"virtio={MAC}"
    payloads, _ = await sync_vm._build_vm_interface_payloads(context, source)
    assert [row["name"] for row in payloads] == ["net0", "net1"]
    assert fetch.await_count <= 1
    ips, _, _ = await sync_vm._collect_vm_ip_networks(context, source)
    assert ips == []


async def test_returning_agent_reuses_existing_slot_without_post(monkeypatch):
    nic = {
        "id": 42,
        "virtual_machine": {"id": 11},
        "name": "net0",
        "mac_address": MAC,
        "enabled": True,
        "tags": [],
    }
    methods = []

    async def request(method, path, *, query=None, **kwargs):
        methods.append(method)
        assert path == "/api/virtualization/interfaces/"
        assert method == "GET"
        body = {"count": 1, "next": None, "previous": None, "results": [nic]}
        return ApiResponse(status=200, text=json.dumps(body))

    context, source, _ = _stage(monkeypatch, None, agent=True)
    context.nb = SimpleNamespace(client=SimpleNamespace(request=request))
    monkeypatch.setattr(network, "_write_vm_interface_sidecars_for_bulk_result", AsyncMock())
    payloads, metadata = await sync_vm._build_vm_interface_payloads(context, source)
    _, ids = await network.bulk_reconcile_vm_interfaces(context.nb, payloads)
    assert list(metadata) == ["11:net0"]
    assert ids == {("net0", 11): 42}
    assert "POST" not in methods


@pytest.mark.parametrize("both_reported", [True, False])
@pytest.mark.parametrize("reverse", [True, False])
async def test_exact_guest_name_reserves_id_before_mac_fallback(
    monkeypatch, both_reported, reverse
):
    mac_b = "aa:bb:cc:dd:ee:01"
    nic = {"id": 42, "name": "ens18", "virtual_machine": 11, "mac_address": mac_b}
    context, source, _ = _stage(monkeypatch, [nic], agent=True)
    source.vm_config["net1"] = f"virtio={mac_b},bridge=vmbr0"
    if reverse:
        source.vm_config = dict(reversed(source.vm_config.items()))
    if both_reported:
        source.guest_agent_interfaces.append(
            {
                "name": "ens19",
                "mac_address": mac_b,
                "ip_addresses": [
                    {"ip_address": "192.0.2.11", "prefix": 24, "ip_address_type": "ipv4"}
                ],
            }
        )

    payloads, metadata = await sync_vm._build_vm_interface_payloads(context, source)
    expected = {"ens18", "ens19" if both_reported else "net1"}
    assert {row["name"] for row in payloads} == expected
    assert len(payloads) == len(metadata) == 2
    ips, _, _ = await sync_vm._collect_vm_ip_networks(context, source)
    assert [(row["address"], row["assigned_object_id"]) for row in ips] == [(IP, 42)]


async def test_repeated_guest_mac_does_not_duplicate_a_guest_interface(monkeypatch):
    nic = {"id": 42, "name": "ens18", "virtual_machine": 11, "mac_address": MAC}
    context, source, _ = _stage(monkeypatch, [nic], agent=True)
    source.vm_config["net1"] = f"virtio={MAC}"
    payloads, metadata = await sync_vm._build_vm_interface_payloads(context, source)
    assert [row["name"] for row in payloads] == ["net0", "net1"]
    assert len(metadata) == 2
    ips, _, _ = await sync_vm._collect_vm_ip_networks(context, source)
    assert ips == []


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "vm_type,strategy",
    [("lxc", "guest_os_model"), ("lxc", "legacy_rename"), ("qemu", "legacy_rename")],
)
async def test_crossed_names_keep_mac_and_ip_on_the_same_interface(
    monkeypatch, vm_type, strategy, reverse
):
    # The slot is a Proxmox configuration key. Both final interface names are unique.
    rows = [
        {"id": 42, "virtual_machine": 11, "name": "net1", "mac_address": MAC},
        {"id": 43, "virtual_machine": 11, "name": "net0", "mac_address": "aa:bb:cc:dd:ee:01"},
    ]
    ctx, source, _ = _stage(monkeypatch, rows, strategy=strategy)
    source.vm_config = {}
    for number, row in enumerate(rows):
        ip = f"192.0.2.{10 + number}"
        name, mac = row["name"], row["mac_address"]
        if vm_type == "lxc":
            config = f"name={name},hwaddr={mac},bridge=vmbr0,ip={ip}/24"
        else:
            config = f"virtio={mac},bridge=vmbr0"
            source.guest_agent_interfaces.append(
                {
                    "name": name,
                    "mac_address": mac,
                    "ip_addresses": [{"ip_address": ip, "prefix": 24, "ip_address_type": "ipv4"}],
                }
            )
        source.vm_config[f"net{number}"] = config
    source.guest_by_name = {g["name"]: g for g in source.guest_agent_interfaces}
    source.guest_by_mac = sync_vm.build_guest_mac_index(source.guest_agent_interfaces)

    if reverse:
        source.vm_config = dict(reversed(source.vm_config.items()))

    payloads, metadata = await sync_vm._build_vm_interface_payloads(ctx, source)
    ips, _, _ = await sync_vm._collect_vm_ip_networks(ctx, source)
    owners = {item["address"]: item["assigned_object_id"] for item in ips}
    assert len(ips) == 2
    assert owners == {"192.0.2.10/24": 42, "192.0.2.11/24": 43}
    assert len(payloads) == len(metadata) == 2
    for row in rows:
        assert metadata[f"11:{row['name']}"]["mac_address"] == row["mac_address"]


async def test_fallback_chain_keeps_slot_names_unique(monkeypatch):
    context, source, _ = _stage(monkeypatch, [])
    source.vm_config = {
        "net0": "name=net1",
        "net1": "name=net2",
        "net2": "name=duplicate",
        "net3": "name=duplicate",
    }
    payloads, metadata = await sync_vm._build_vm_interface_payloads(context, source)
    assert {row["name"] for row in payloads} == set(source.vm_config)
    assert len(metadata) == 4


@pytest.mark.parametrize("reverse", [False, True])
async def test_guest_agent_outage_does_not_swap_primary_macs(monkeypatch, reverse):
    """The same two NICs remain connected during all three inventory passes."""
    mac_b = "aa:bb:cc:dd:ee:01"
    rows = [
        {"id": 42, "virtual_machine": 11, "name": "net1", "mac_address": MAC},
        {"id": 43, "virtual_machine": 11, "name": "net0", "mac_address": mac_b},
    ]
    ctx, source, _ = _stage(monkeypatch, rows, strategy="legacy_rename")
    ctx.sync_mac = True
    source.vm_config = {"net0": f"virtio={MAC}", "net1": f"virtio={mac_b}"}
    if reverse:
        source.vm_config = dict(reversed(source.vm_config.items()))
    guests = [{"name": r["name"], "mac_address": r["mac_address"]} for r in rows]
    ids = {(r["name"], 11): r["id"] for r in rows}
    # Match the strict NetBox lookup by both address and interface ID.
    mac_ids = {(r["id"], r["mac_address"].upper()): i for i, r in enumerate(rows, 100)}
    primary = {pk: mac_id for (pk, _mac), mac_id in mac_ids.items()}
    changes = []

    async def reconcile(_nb, _path, *, payload, **_kwargs):
        key = (payload["assigned_object_id"], payload["mac_address"])
        return {"id": mac_ids.setdefault(key, 100 + len(mac_ids))}

    async def first(_nb, _path, *, query):
        return {"primary_mac_address": {"id": primary[query["id"]]}}

    async def patch(_nb, _path, pk, data):
        primary[pk] = data["primary_mac_address"]
        address = next(
            mac for (owner, mac), value in mac_ids.items() if value == primary[pk] and owner == pk
        )
        next(row for row in rows if row["id"] == pk)["mac_address"] = address
        changes.append((phase, pk, address))
        return {"id": pk, **data}

    monkeypatch.setattr(mac_address, "rest_reconcile_async", reconcile)
    monkeypatch.setattr(mac_address, "rest_first_async", first)
    monkeypatch.setattr(mac_address, "rest_patch_async", patch)
    for phase, observed in [("online", guests), ("silent", []), ("back", guests)]:
        source.guest_agent_interfaces = observed
        source.guest_by_name = {g["name"]: g for g in observed}
        source.guest_by_mac = sync_vm.build_guest_mac_index(observed)
        payloads, ctx.all_interface_info = await sync_vm._build_vm_interface_payloads(ctx, source)
        assert {p["name"] for p in payloads} == {"net0", "net1"}
        await sync_vm._reconcile_vm_interface_macs(ctx, ids)
    assert not changes, changes
    assert len(mac_ids) == 2


@pytest.mark.parametrize("strategy", ["legacy_rename", "guest_os_model"])
async def test_silent_mac_cycle_respects_naming_strategy(monkeypatch, strategy):
    macs = [MAC, "aa:bb:cc:dd:ee:01", "aa:bb:cc:dd:ee:02"]
    rows = [
        {"id": 42 + i, "virtual_machine": 11, "name": f"net{(i + 1) % 3}", "mac_address": mac}
        for i, mac in enumerate(macs)
    ]
    ctx, source, _ = _stage(monkeypatch, rows, strategy=strategy)
    source.vm_config = {f"net{i}": f"virtio={mac}" for i, mac in enumerate(macs)}
    nics = await sync_vm._plan_staged_vm_nics(ctx, source, require_ids=True)
    expected = [42, 43, 44] if strategy == "legacy_rename" else [44, 42, 43]
    assert [nic.interface_id for nic in nics] == expected


async def test_silent_mac_chain_cannot_displace_explicit_name(monkeypatch):
    macs = [MAC, "aa:bb:cc:dd:ee:01", "aa:bb:cc:dd:ee:02"]
    rows = [
        {"id": 42 + i, "virtual_machine": 11, "name": f"net{i}", "mac_address": macs[i - 1]}
        for i in range(3)
    ]
    ctx, source, _ = _stage(monkeypatch, rows)
    source.vm_config = {f"net{i}": f"virtio={mac}" for i, mac in enumerate(macs)}
    source.guest_agent_interfaces = [{"name": "net2", "mac_address": macs[2]}]
    nics = await sync_vm._plan_staged_vm_nics(ctx, source, require_ids=True)
    assert [(nic.name, nic.interface_id) for nic in nics] == [
        ("net0", 42),
        ("net1", 43),
        ("net2", 44),
    ]


async def test_collision_restores_silent_mac_owners_before_binding(monkeypatch):
    # B is the only reported NIC. Its new name collides with C and the
    # fallback to net1 also displaces A, which NetBox already knows as net1.
    macs = (MAC, "aa:bb:cc:dd:ee:01", "aa:bb:cc:dd:ee:02")
    names = ("net1", "net0", "net2")
    rows = [
        {"id": 42 + i, "virtual_machine": 11, "name": names[i], "mac_address": mac}
        for i, mac in enumerate(macs)
    ]
    ctx, source, _ = _stage(monkeypatch, rows, strategy="legacy_rename")
    source.vm_config = {f"net{i}": f"virtio={mac}" for i, mac in enumerate(macs)}
    source.guest_agent_interfaces = [{"name": "net2", "mac_address": macs[1]}]
    nics = await sync_vm._plan_staged_vm_nics(ctx, source, require_ids=True)
    assert [(nic.mac, nic.name, nic.interface_id) for nic in nics] == [
        (row["mac_address"], row["name"], row["id"]) for row in rows
    ]


@pytest.mark.parametrize(
    "model0,model1",
    [*product(QEMU_MODELS, repeat=2), ("e1000", "e1000-82540em"), ("pcnet", "vmxnet3")],
)
@pytest.mark.parametrize(
    "strategy",
    ["guest_os_model", "legacy_rename"],
)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("visible", [0, 1, 2], ids=["only-net0", "only-net1", "both"])
async def test_partial_guest_report_keeps_only_the_mac_matched_owner(
    monkeypatch, strategy, reverse, visible, model0, model1
):
    macs = (MAC, "aa:bb:cc:dd:ee:01")
    addresses = ("192.0.2.10", "192.0.2.11")
    names = ("net1", "net0") if strategy == "legacy_rename" else ("net0", "net1")
    rows = [
        {"id": 42 + i, "virtual_machine": 11, "name": names[i], "mac_address": macs[i]}
        for i in range(2)
    ]
    ctx, source, _ = _stage(monkeypatch, None, strategy=strategy)
    source.vm_config = {
        "net0": f"{model0}={macs[0]},bridge=vmbr0",
        "net1": f"{model1}={macs[1]},bridge=vmbr0",
    }
    if reverse:
        source.vm_config = dict(reversed(source.vm_config.items()))
    known = [0, 1] if visible == 2 else [visible]
    source.guest_agent_interfaces = [
        {
            "name": f"net{1 - i}",
            "mac_address": macs[i],
            "ip_addresses": [{"ip_address": addresses[i], "prefix": 24, "ip_address_type": "ipv4"}],
        }
        for i in known
    ]
    ctx.overwrite_flags = None
    existing = [
        {
            "id": 700 + i,
            "address": f"{addresses[i]}/24",
            "assigned_object_id": 42 + i,
            "assigned_object_type": "virtualization.vminterface",
            "vrf": None,
            "tags": [{"slug": "proxbox"}],
        }
        for i in range(2)
    ]

    # Only the reported NICs may lose a previously managed address.
    existing.extend(
        {**existing[i], "id": 800 + i, "address": f"192.0.2.{20 + i}/24"} for i in range(2)
    )

    async def inventory(_nb, path, *, query):
        if path == "/api/virtualization/interfaces/":
            return rows
        assert path == "/api/ipam/ip-addresses/"
        if "vminterface_id" in query:
            return [r for r in existing if r["assigned_object_id"] == query["vminterface_id"]]
        return [r for r in existing if r["address"].split("/")[0] in query["address"]]

    reconcile = AsyncMock(return_value=SimpleNamespace(records=[]))
    delete = AsyncMock(return_value=1)
    monkeypatch.setattr(netbox_rest, "rest_list_async", inventory)
    monkeypatch.setattr(network, "rest_list_async", inventory)
    monkeypatch.setattr(network, "rest_bulk_reconcile_async", reconcile)
    monkeypatch.setattr(network, "rest_bulk_delete_async", delete)

    # Full VM sync and both staged passes must agree on the guest address owner.
    ctx.pxs = ctx.cluster_status = []
    ctx.assign_vm_interface_ips = ctx.sync_vm_interface_macs = True
    monkeypatch.setattr(sync_vm, "_resolve_vm_dns_name", AsyncMock(return_value=None))
    tasks = await sync_vm._vm_task_interface_kwargs(
        ctx,
        cluster_name=source.cluster_name,
        resource={"type": "qemu", "vmid": 101},
        vm_config=source.vm_config,
        virtual_machine=source.netbox_vm,
        device=None,
        now=ctx.now,
        guest_interfaces=source.guest_agent_interfaces,
    )
    payloads, _ = await sync_vm._build_vm_interface_payloads(ctx, source)
    assert [t["interface_name"] for t in tasks] == [p["name"] for p in payloads]
    assert len({p["name"] for p in payloads}) == 2
    assert sorted(t["guest_iface"]["mac_address"] for t in tasks if t["guest_iface"]) == sorted(
        macs[i] for i in known
    )
    (
        ctx.all_ip_payloads,
        ctx.vms_with_first_ips,
        ctx.all_ip_info,
    ) = await sync_vm._collect_vm_ip_networks(ctx, source)
    await sync_vm._exclude_shared_vm_ips(ctx)
    _, error = await sync_vm._bulk_reconcile_vm_ips(ctx)
    assert error is None
    planned = sorted(
        (p["address"], p["assigned_object_id"])
        for call in reconcile.await_args_list
        for p in call.kwargs["payloads"]
    )
    removed = [pk for call in delete.await_args_list for pk in call.args[2]]
    assert planned == sorted((f"{addresses[i]}/24", 42 + i) for i in known)
    assert sorted(removed) == sorted(800 + i for i in known)


async def test_partial_guest_keeps_ip_when_netbox_still_uses_slot_names(monkeypatch):
    mac_b = "aa:bb:cc:dd:ee:01"
    rows = [
        {"id": 42, "virtual_machine": 11, "name": "net0", "mac_address": MAC},
        {"id": 43, "virtual_machine": 11, "name": "net1", "mac_address": mac_b},
    ]
    ctx, source, _ = _stage(monkeypatch, rows, agent=True)
    source.guest_agent_interfaces[0]["name"] = "net1"
    source.vm_config["net1"] = f"virtio={mac_b}"
    ips, _, _ = await sync_vm._collect_vm_ip_networks(ctx, source)
    assert [(ip["address"], ip["assigned_object_id"]) for ip in ips] == [(IP, 42)]


@pytest.mark.parametrize("mac", [None, MAC.upper(), MAC.replace(":", "-")])
def test_name_fallback_requires_compatible_mac(mac):
    guest = {"name": "net0", "mac_address": mac}
    _, matched = sync_vm._match_vm_guest_interface("net0", {"virtio": MAC}, {"net0": guest}, {})
    assert matched is guest
