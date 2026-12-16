"""Synthetic tests for Phase 1.3: reference-line-driven template nodes."""
from pathlib import Path
import numpy as np
import pytest

from rxlkit import (
    Corridor,
    PlanFeature,
    channel_surface,
    resolve_reference_lines,
    sample_reference_line,
    tin,
    write_rxl,
)


def _base_spec():
    return {
        "name": "WIDEN_RD",
        "station_interval": 5.0,
        "horizontal": {
            "start_station": 100.0,
            "pis": [
                {"north": 1000.0, "east": 2000.0},
                {"north": 1000.0, "east": 2040.0},
            ],
        },
        "vertical": {
            "vpis": [
                {"station": 100.0, "elevation": 100.0},
                {"station": 140.0, "elevation": 100.4},
            ],
        },
    }


def test_ref_line_offset_mode_widening_and_fallback(tmp_path: Path):
    """Right EOP widens from +3.5 m to +6.5 m between Sta 110 and 130 via a 2D reference line
    while keeping -2% crossfall; stations outside 110..130 fall back to default 3.5 m."""
    spec = _base_spec()
    spec["templates"] = {
        "records": {
            "LT": [{"h": 3.5, "slope": -2.0, "code": "EOP"}],
            "RT": [
                {"h": 3.5, "slope": -2.0, "code": "EOP", "ref": "RT_FLARE", "ref_mode": "offset"},
                {"h": 1.0, "ratio": -2.0, "code": "SHLD"},
            ],
        },
        "positions": [
            {"station": 100.0, "left": "LT", "right": "RT"},
            {"station": 140.0, "left": "LT", "right": "RT"},
        ],
    }
    # Eastbound CL at N=1000 -> Right side is -North
    rt_flare = [
        (1000.0 - 3.5, 2010.0),  # Sta 110, off +3.5
        (1000.0 - 6.5, 2020.0),  # Sta 120, off +6.5
        (1000.0 - 3.5, 2030.0),  # Sta 130, off +3.5
    ]

    rxl_path = tmp_path / "widened.rxl"
    write_rxl(rxl_path, spec, ref_lines={"RT_FLARE": rt_flare}, ref_step=5.0)
    cor = Corridor.load(rxl_path)

    # Sta 100 (before flare): default 3.5 m at -2% -> z = 100.0 - 0.07 = 99.93
    rt_100 = cor.side(100.0, "R")
    assert rt_100[0] == pytest.approx((3.5, 99.93), abs=1e-4)
    assert rt_100[1] == pytest.approx((4.5, 99.43), abs=1e-4)

    # Sta 120 (peak flare): offset +6.5 m at -2% -> z = 100.20 - 0.13 = 100.07
    rt_120 = cor.side(120.0, "R")
    assert rt_120[0] == pytest.approx((6.5, 100.07), abs=1e-4)
    assert rt_120[1] == pytest.approx((7.5, 99.57), abs=1e-4)

    # Sta 140 (after flare): back to default 3.5 m
    rt_140 = cor.side(140.0, "R")
    assert rt_140[0] == pytest.approx((3.5, 100.33), abs=1e-4)

    # Resulting TIN passes quality checks
    surf = channel_surface(cor, step=2.5, name="WIDEN_TIN")
    assert tin.quality_ok(tin.quality(surf.points, surf.faces))


def test_ref_line_3d_offset_z_and_plan_feature(tmp_path: Path):
    """3D PlanFeature drives both offset and elevation of a ditch bottom node."""
    spec = _base_spec()
    spec["templates"] = {
        "records": {
            "LT": [
                {"h": 3.5, "slope": -2.0, "code": "EOP"},
                {"h": 1.6, "v": -0.8, "code": "DITCH_IN", "ref": "DITCH_3D", "ref_mode": "offset_z"},
            ],
            "RT": [{"h": 3.5, "slope": -2.0, "code": "EOP"}],
        },
        "positions": [
            {"station": 100.0, "left": "LT", "right": "RT"},
            {"station": 140.0, "left": "LT", "right": "RT"},
        ],
    }
    # Left of eastbound CL = +North; ditch invert drops from 99.00 at Sta 100 to 98.20 at Sta 140,
    # while shifting outward from -5.0 m to -6.0 m
    ditch_pf = PlanFeature(
        name="DITCH_3D",
        points=np.array([
            [1005.0, 2000.0, 99.00],
            [1006.0, 2040.0, 98.20],
        ]),
    )
    rxl_path = tmp_path / "ditch3d.rxl"
    write_rxl(rxl_path, spec, ref_lines={"DITCH_3D": ditch_pf}, ref_step=10.0)
    cor = Corridor.load(rxl_path)

    # At Sta 120 (midpoint): offset = -5.5 m, Z = 98.60 m
    lt_120 = cor.side(120.0, "L")
    assert lt_120[1] == pytest.approx((-5.5, 98.60), abs=1e-4)


def test_ref_line_z_only_mode(tmp_path: Path):
    """ref_mode='z' holds horizontal distance h and overrides elevation from a 3D reference line."""
    spec = _base_spec()
    spec["templates"] = {
        "records": {
            "S": [{"h": 3.5, "v": -0.07, "code": "EOP", "ref": "GRADE_LINE", "ref_mode": "z"}],
        },
        "positions": [
            {"station": 100.0, "left": "S", "right": "S"},
            {"station": 140.0, "left": "S", "right": "S"},
        ],
    }
    grade_line = [
        (1000.0, 2000.0, 99.50),
        (1000.0, 2040.0, 99.90),
    ]
    resolved = resolve_reference_lines(spec, {"GRADE_LINE": grade_line}, step=20.0)
    rxl_path = tmp_path / "zonly.rxl"
    write_rxl(rxl_path, resolved)
    cor = Corridor.load(rxl_path)

    # Offset stays 3.5 m, Z matches grade_line (99.70 at Sta 120)
    assert cor.side(120.0, "R")[0] == pytest.approx((3.5, 99.70), abs=1e-4)
    assert cor.side(120.0, "L")[0] == pytest.approx((-3.5, 99.70), abs=1e-4)


def test_sample_reference_line_sorts_reversed_polyline(tmp_path: Path):
    spec = _base_spec()
    spec["templates"] = {
        "records": {"S": [{"h": 3.5, "v": -0.07, "code": "EOP"}]},
        "positions": [
            {"station": 100.0, "left": "S", "right": "S"},
            {"station": 140.0, "left": "S", "right": "S"},
        ],
    }
    rxl_path = tmp_path / "base.rxl"
    write_rxl(rxl_path, spec)
    al = Corridor.load(rxl_path).alignment

    # Reversed station order
    pts = [(1004.0, 2030.0, 99.2), (1003.5, 2010.0, 99.8)]
    stas, offs, zs = sample_reference_line(al, pts)
    assert stas.tolist() == pytest.approx([110.0, 130.0], abs=1e-4)
    assert offs.tolist() == pytest.approx([-3.5, -4.0], abs=1e-4)
    assert zs.tolist() == pytest.approx([99.8, 99.2], abs=1e-4)
