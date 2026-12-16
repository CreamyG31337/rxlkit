"""Synthetic tests for Phase 2.3: clothoid spirals in builder + reusable sub-templates & mirroring."""
from pathlib import Path
import math
import pytest

from rxlkit import Corridor, build_rxl, channel_surface, expand_templates, tin, write_rxl


def test_symmetric_clothoid_spiral_round_trip(tmp_path: Path):
    """Right-turning 90 deg PI with R=50 m and symmetric 25 m clothoid entry/exit spirals."""
    spec = {
        "name": "SPIRAL_RD",
        "station_interval": 5.0,
        "horizontal": {
            "start_station": 100.0,
            "pis": [
                {"north": 1000.0, "east": 2000.0},
                {"north": 1100.0, "east": 2000.0, "radius": 50.0, "spiral": 25.0},
                {"north": 1100.0, "east": 2100.0},
            ],
        },
        "vertical": {
            "vpis": [
                {"station": 100.0, "elevation": 100.0},
                {"station": 300.0, "elevation": 102.0},
            ],
        },
        "templates": {
            "records": {"LANE": [{"h": 3.5, "slope": -2.0, "code": "EOP"}]},
            "positions": [
                {"station": 100.0, "both": "LANE"},
                {"station": 250.0, "both": "LANE"},
            ],
        },
    }
    rxl_path = tmp_path / "spiral.rxl"
    write_rxl(rxl_path, spec)

    cor = Corridor.load(rxl_path)
    tags = [el["tag"] for el in cor.alignment.elements]
    assert tags == ["Straight", "EntrySpiral", "Arc", "ExitSpiral", "Straight"]

    # Closure of every horizontal element (including EntrySpiral & ExitSpiral) < 0.5 mm
    for tag, sta, dn, de in cor.alignment.closure():
        assert math.hypot(dn, de) < 5e-4, f"{tag} at {sta:.2f} closure error ({dn:.5f}, {de:.5f})"

    # Start and end coordinates match PI 0 and PI 2 exactly
    n0, e0, az0 = cor.alignment.at(cor.alignment.start)
    n1, e1, az1 = cor.alignment.at(cor.alignment.end)
    assert (n0, e0) == pytest.approx((1000.0, 2000.0), abs=1e-4)
    assert (n1, e1) == pytest.approx((1100.0, 2100.0), abs=1e-3)
    assert math.degrees(az0) == pytest.approx(0.0, abs=1e-4)
    assert math.degrees(az1) == pytest.approx(90.0, abs=1e-4)

    surf = channel_surface(cor, step=2.5, name="SPIRAL_TIN")
    assert tin.quality_ok(tin.quality(surf.points, surf.faces))


def test_asymmetric_left_clothoid_spiral_closure(tmp_path: Path):
    """Left-turning curve with asymmetric spiral_in=20 m, spiral_out=30 m around R=60 m."""
    spec = {
        "name": "ASYM_SPIRAL",
        "station_interval": 5.0,
        "horizontal": {
            "start_station": 0.0,
            "pis": [
                {"north": 1000.0, "east": 2000.0},
                {"north": 1120.0, "east": 2000.0, "radius": 60.0, "spiral_in": 20.0, "spiral_out": 30.0},
                {"north": 1120.0, "east": 1880.0},
            ],
        },
        "vertical": {
            "vpis": [
                {"station": 0.0, "elevation": 100.0},
                {"station": 250.0, "elevation": 100.0},
            ],
        },
        "templates": {
            "records": {"S": [{"h": 3.5, "v": -0.07, "code": "EOP"}]},
            "positions": [
                {"station": 0.0, "left": "S", "mirror": True},
                {"station": 200.0, "right": "S", "mirror": True},
            ],
        },
    }
    rxl_path = tmp_path / "asym.rxl"
    write_rxl(rxl_path, spec)

    cor = Corridor.load(rxl_path)
    tags = [el["tag"] for el in cor.alignment.elements]
    assert tags == ["Straight", "EntrySpiral", "Arc", "ExitSpiral", "Straight"]
    assert cor.alignment.elements[1]["L"] == pytest.approx(20.0)
    assert cor.alignment.elements[3]["L"] == pytest.approx(30.0)
    for tag, sta, dn, de in cor.alignment.closure():
        assert math.hypot(dn, de) < 5e-4, f"{tag} closure err ({dn:.5f}, {de:.5f})"
    # Mirror shortcut applied S to both sides
    assert cor.side(100.0, "L")[0] == pytest.approx((-3.5, 99.93), abs=1e-5)
    assert cor.side(100.0, "R")[0] == pytest.approx((+3.5, 99.93), abs=1e-5)


def test_reusable_subtemplates_and_cycle_detection(tmp_path: Path):
    spec = {
        "name": "SUB_RD",
        "station_interval": 5.0,
        "horizontal": {
            "start_station": 100.0,
            "pis": [
                {"north": 1000.0, "east": 2000.0},
                {"north": 1000.0, "east": 2030.0},
            ],
        },
        "vertical": {
            "vpis": [
                {"station": 100.0, "elevation": 100.0},
                {"station": 130.0, "elevation": 100.0},
            ],
        },
        "templates": {
            "subtemplates": {
                "DITCH_BOTTOM": [{"h": 0.6, "v": 0.0, "code": "DITCH_OUT"}],
                "ROCK_DITCH": [
                    {"h": 1.6, "ratio": -2.0, "code": "DITCH_IN"},
                    {"include": "DITCH_BOTTOM"},
                ],
            },
            "records": {
                "FULL": [
                    {"h": 3.5, "slope": -2.0, "code": "EOP"},
                    {"include": "ROCK_DITCH"},
                ],
            },
            "positions": [
                {"station": 100.0, "both": "FULL"},
                {"station": 130.0, "both": "FULL"},
            ],
        },
    }
    rxl_path = tmp_path / "sub.rxl"
    write_rxl(rxl_path, spec)
    cor = Corridor.load(rxl_path)
    rt = cor.side(115.0, "R")
    assert len(rt) == 3
    assert rt[0] == pytest.approx((3.5, 99.93), abs=1e-5)
    assert rt[1] == pytest.approx((5.1, 99.13), abs=1e-5)
    assert rt[2] == pytest.approx((5.7, 99.13), abs=1e-5)

    # Cycle detection
    bad = {
        "templates": {
            "subtemplates": {"A": [{"include": "B"}], "B": [{"include": "A"}]},
            "records": {"R": [{"include": "A"}]},
            "positions": [],
        }
    }
    with pytest.raises(ValueError, match="cyclic"):
        expand_templates(bad)
