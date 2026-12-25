"""Regression tests for sparse Proxmox VM ``net<N>`` config keys."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path

from proxbox_api.routes.virtualization.virtual_machines.sync_vm import _parse_vm_networks
from proxbox_api.schemas.virtualization import VMConfig
from proxbox_api.services.sync.individual.helpers import extract_net_interface_config
from proxbox_api.services.sync.vm_filter import parse_network_config
from proxbox_api.services.sync.vm_helpers import (
    iter_proxmox_net_config_items,
    parse_proxmox_net_configs,
)

SPARSE_QEMU_CONFIG: dict[str, object] = {
    "name": "dc-gw-beta-node1-ah-ams3",
    "agent": "1",
    "net19": "virtio=BC:24:11:EC:FA:57,bridge=vmbr258,mtu=1,queues=4",
    "net9": "virtio=BC:24:11:93:EC:1C,bridge=vmbr248,mtu=1,queues=4",
    "net2": "virtio=BC:24:11:E8:44:8E,bridge=vmbr244,mtu=1,queues=4",
    "net1": "virtio=BC:24:11:0D:43:B8,bridge=vmbr240,mtu=1500,queues=4",
    "netboot": "should-not-be-treated-as-a-network-interface",
    "running-nets-host-mtu": "vmbr240=1500",
}


def _network_keys(networks: Iterable[Mapping[str, object]]) -> list[str]:
    return [next(iter(network.keys())) for network in networks]


def test_sparse_qemu_net_keys_are_parsed_without_net0():
    """Bulk VM-interface sync must not stop just because ``net0`` is absent."""
    expected_keys = ["net1", "net2", "net9", "net19"]

    assert _network_keys(parse_proxmox_net_configs(SPARSE_QEMU_CONFIG)) == expected_keys
    assert _network_keys(_parse_vm_networks(SPARSE_QEMU_CONFIG)) == expected_keys
    assert _network_keys(parse_network_config(SPARSE_QEMU_CONFIG)) == expected_keys
    assert list(extract_net_interface_config(SPARSE_QEMU_CONFIG)) == expected_keys


def test_proxmox_net_key_iterator_excludes_net_prefix_lookalikes():
    keys = [key for key, _value in iter_proxmox_net_config_items(SPARSE_QEMU_CONFIG)]

    assert keys == ["net1", "net2", "net9", "net19"]
    assert "netboot" not in keys
    assert "running-nets-host-mtu" not in keys


def test_vm_config_schema_networks_accept_sparse_qemu_net_keys():
    config = VMConfig.model_validate(
        {
            "name": "dc-gw-beta-node1-ah-ams3",
            "memory": "8192",
            "agent": "1",
            "net10": "virtio=BC:24:11:D5:A5:3D,bridge=vmbr249",
            "net2": "virtio=BC:24:11:E8:44:8E,bridge=vmbr244",
            "net1": "virtio=BC:24:11:0D:43:B8,bridge=vmbr240",
        }
    )

    assert _network_keys(config.networks) == ["net1", "net2", "net10"]
    net1 = config.networks[0]["net1"]
    assert isinstance(net1, dict)
    assert net1["bridge"] == "vmbr240"


def test_model_mac_fallback_preserves_explicit_addresses_and_ignores_non_macs():
    mac = "BC:24:11:EC:FA:57"
    other = "BC:24:11:EC:FA:58"
    config: dict[str, object] = {
        "net0": f"e1000={mac},bridge=vmbr0",
        "net1": f"vmxnet3={mac},hwaddr={other}",
        "net2": "rtl8139=invalid",
        "net3": f"virtio={other},e1000e={mac}",
    }
    expected = {
        "net0": {"e1000": mac, "hwaddr": mac, "bridge": "vmbr0"},
        "net1": {"vmxnet3": mac, "hwaddr": other},
        "net2": {"rtl8139": "invalid"},
        "net3": {"virtio": other, "e1000e": mac},
    }
    assert extract_net_interface_config(config) == expected
    assert _parse_vm_networks(config) == [{key: value} for key, value in expected.items()]


def test_qemu_macaddr_and_model_aliases_reach_both_sync_paths():
    """Catch new QEMU NIC models when the bundled Proxmox schemas change."""
    root = Path(__file__).resolve().parents[1] / "proxbox_api/generated/proxmox"
    models = set()
    for path in root.glob("*/raw_capture.json"):
        endpoints = json.loads(path.read_bytes())["merged_endpoints"]
        create = endpoints["/nodes/{node}/qemu"]["methods"]["POST"]
        net = create["parameters"]["properties"]["net[n]"]["format"]
        models.update(net["model"]["enum"])
    assert "virtio" in models

    mac = "BC:24:11:EC:FA:57"
    for model in sorted(models):
        config: dict[str, object] = {
            "net0": f"{model}={mac}",
            "net1": f"model={model},macaddr={mac}",
        }
        expected = {
            "net0": {model: mac} if model == "virtio" else {model: mac, "hwaddr": mac},
            "net1": {"model": model, "macaddr": mac, "hwaddr": mac},
        }
        assert extract_net_interface_config(config) == expected
        assert _parse_vm_networks(config) == [{key: value} for key, value in expected.items()]
