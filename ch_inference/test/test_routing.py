from types import SimpleNamespace

import pytest

from ch_inference.routing import (
    parse_policy_routes,
    select_policy_route,
    task_route_candidates,
)


def ns(**kwargs):
    return SimpleNamespace(**kwargs)


def test_task_route_candidates_include_exact_and_short_aliases():
    task = ns(
        port_type="sfp",
        target_module_name="nic_card_mount_4",
        port_name="sfp_port_1",
    )

    assert task_route_candidates(task) == [
        "sfp/nic_card_mount_4/sfp_port_1",
        "nic_card_mount_4/sfp_port_1",
        "m4_p1",
        "sfp/m4_p1",
        "m4p1",
        "sfp/m4p1",
        "mount4_port1",
        "sfp/mount4_port1",
        "mount4/port1",
        "sfp/mount4/port1",
        "nic_card_mount_4",
        "sfp",
    ]


def test_task_route_candidates_include_sc_aliases():
    task = ns(
        port_type="sc",
        target_module_name="sc_port_1",
        port_name="sc_port_base",
    )

    assert task_route_candidates(task) == [
        "sc/sc_port_1/sc_port_base",
        "sc_port_1/sc_port_base",
        "sc1",
        "sc/sc1",
        "sc_1",
        "sc/sc_1",
        "sc_port_1_base",
        "sc/sc_port_1_base",
        "sc1_base",
        "sc/sc1_base",
        "sc_port_1",
        "sc",
    ]


def test_parse_policy_routes_requires_json_object():
    assert parse_policy_routes('{"m4_p1": "/tmp/ckpt"}') == {"m4_p1": "/tmp/ckpt"}
    with pytest.raises(ValueError, match="JSON/YAML object"):
        parse_policy_routes("[]")


def test_parse_policy_routes_accepts_common_shell_friendly_forms():
    assert parse_policy_routes("{'m4_p1': '/tmp/ckpt',}") == {"m4_p1": "/tmp/ckpt"}
    assert parse_policy_routes("m4_p1: /tmp/ckpt\nm0_p0: yl/act_m0p0") == {
        "m4_p1": "/tmp/ckpt",
        "m0_p0": "yl/act_m0p0",
    }


def test_select_policy_route_selects_specific_route():
    task = ns(
        port_type="sfp",
        target_module_name="nic_card_mount_4",
        port_name="sfp_port_1",
    )

    key, path = select_policy_route(
        task,
        {"m4_p1": "/tmp/m4p1"},
    )

    assert key == "m4_p1"
    assert path == "/tmp/m4p1"
