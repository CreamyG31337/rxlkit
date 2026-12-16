"""Synthetic tests for rxlkit.junctions (trim_rxl, clip_tin_outside_alignment, structure_layer_features)."""
from pathlib import Path
import numpy as np
import pytest

from rxlkit import (
    Corridor,
    build_rxl,
    channel_surface,
    clip_tin_outside_alignment,
    structure_layer_features,
    trim_rxl,
    write_rxl,
)


def _make_straight_corridor_spec(name="SIDE_RD", start_n=1000.0, start_e=2000.0):
    """Simple 40 m eastbound corridor with a 3.5 m lane + 2H:1V ditch + 1H:4V backslope."""
    tpl_l = [
        {"h": 3.5, "v": -0.07, "code": "EOP"},
        {"h": 1.6, "v": -0.80, "code": "DITCH_IN"},
        {"h": 0.6, "v": 0.00, "code": "DITCH_OUT"},
        {"h": 0.5, "v": 2.00, "code": "BACKSLOPE"},
    ]
    tpl_r = [
        {"h": 3.5, "v": -0.07, "code": "EOP"},
        {"h": 1.6, "v": -0.80, "code": "DITCH_IN"},
        {"h": 0.6, "v": 0.00, "code": "DITCH_OUT"},
        {"h": 0.5, "v": 2.00, "code": "BACKSLOPE"},
    ]
    return {
        "name": name,
        "station_interval": 2.0,
        "horizontal": {
            "start_station": 100.0,
            "pis": [
                {"north": start_n, "east": start_e},
                {"north": start_n, "east": start_e + 40.0},
            ],
        },
        "vertical": {
            "vpis": [
                {"station": 100.0, "elevation": 100.0},
                {"station": 140.0, "elevation": 100.4},
            ],
        },
        "templates": {
            "records": {"L1": tpl_l, "R1": tpl_r},
            "positions": [
                {"station": 100.0, "left": "L1", "right": "R1"},
                {"station": 110.0, "left": "L1", "right": "R1"},
                {"station": 120.0, "left": "L1", "right": "R1"},
                {"station": 130.0, "left": "L1", "right": "R1"},
                {"station": 140.0, "left": "L1", "right": "R1"},
            ],
        },
    }


def test_trim_rxl_start_and_end(tmp_path: Path):
    src = tmp_path / "full.rxl"
    dst = tmp_path / "trimmed.rxl"
    write_rxl(src, _make_straight_corridor_spec())

    dropped_before, dropped_after, kept = trim_rxl(src, dst, start_station=110.0, end_station=130.0)
    assert dropped_before == 1
    assert dropped_after == 1
    assert kept == 3

    cor = Corridor.load(dst)
    assert cor.extent[0] == pytest.approx(110.0, abs=1e-4)
    assert cor.extent[1] == pytest.approx(130.0, abs=1e-4)


def test_clip_tin_outside_curved_alignment(tmp_path: Path):
    """Side road TIN overlaps a curved main road; clipping along main road left shoulder (-3.5 m)
    must remove all geometry inside main road off > -3.5 m without dropping the rest."""
    # Curved main road running north-to-east around a 30 m radius
    main_spec = {
        "name": "MAIN_RD",
        "station_interval": 2.0,
        "horizontal": {
            "start_station": 0.0,
            "pis": [
                {"north": 1000.0, "east": 2000.0},
                {"north": 1040.0, "east": 2000.0, "radius": 30.0},
                {"north": 1040.0, "east": 2040.0},
            ],
        },
        "vertical": {
            "vpis": [
                {"station": 0.0, "elevation": 100.0},
                {"station": 67.12, "elevation": 100.0},
            ],
        },
        "templates": {
            "records": {"L": [{"h": 3.5, "v": -0.07, "code": "EOP"}], "R": [{"h": 3.5, "v": -0.07, "code": "EOP"}]},
            "positions": [
                {"station": 0.0, "left": "L", "right": "R"},
                {"station": 67.0, "left": "L", "right": "R"},
            ],
        },
    }
    main_rxl = tmp_path / "main.rxl"
    write_rxl(main_rxl, main_spec)
    main_cor = Corridor.load(main_rxl)

    # Side road starting inside main road and running NW (onto main road's left side)
    side_spec = {
        "name": "SIDE_RD",
        "station_interval": 2.0,
        "horizontal": {
            "start_station": 0.0,
            "pis": [
                {"north": 1030.0, "east": 2005.0},
                {"north": 1055.0, "east": 1980.0},
            ],
        },
        "vertical": {
            "vpis": [
                {"station": 0.0, "elevation": 100.0},
                {"station": 35.35, "elevation": 100.0},
            ],
        },
        "templates": {
            "records": {"L": [{"h": 12.0, "v": 0.0, "code": "EOP"}], "R": [{"h": 12.0, "v": 0.0, "code": "EOP"}]},
            "positions": [
                {"station": 0.0, "left": "L", "right": "R"},
                {"station": 35.0, "left": "L", "right": "R"},
            ],
        },
    }
    side_rxl = tmp_path / "side.rxl"
    write_rxl(side_rxl, side_spec)
    side_cor = Corridor.load(side_rxl)
    raw_tin = channel_surface(side_cor, step=2.0, name="SIDE_TIN")

    clipped, n_drop, n_split = clip_tin_outside_alignment(
        raw_tin, main_cor.alignment, offset=-3.5, side="left", sta_range=(5.0, 60.0), max_edge=1.0
    )
    assert len(clipped.faces) > 0
    assert (n_drop + n_split) > 0

    # Verify NO vertex of the clipped TIN lies inside main road off > -3.5 (within tolerance)
    for n, e, _ in clipped.points:
        ss, so = main_cor.alignment.station_offset(float(n), float(e))
        if 5.0 <= ss <= 60.0:
            assert so <= -3.5 + 1e-2, f"clipped point intrudes into main road: sta={ss:.2f} off={so:.3f}"


def test_structure_layer_features(tmp_path: Path):
    rxl_path = tmp_path / "road.rxl"
    write_rxl(rxl_path, _make_straight_corridor_spec())
    cor = Corridor.load(rxl_path)

    feats = structure_layer_features(
        cor,
        [("BASE", 0.15), ("SUBBASE", 0.45), ("SUBGRADE", 0.80)],
        step=5.0,
        foreslope_h_per_v=2.0,
    )
    names = {f.name for f in feats}
    assert names == {
        "BASE-CL", "BASE-LT", "BASE-RT",
        "SUBBASE-CL", "SUBBASE-LT", "SUBBASE-RT",
        "SUBGRADE-CL", "SUBGRADE-LT", "SUBGRADE-RT",
    }

    by_name = {f.name: f for f in feats}
    # At station 100.0 (CL N=1000, E=2000, Z=100.0; EOP offset 3.5, Z=99.93):
    # BASE (-0.15 m) widens by 2 * 0.15 = 0.30 -> offset 3.80, Z = 99.78
    base_lt0 = by_name["BASE-LT"].points[0]
    assert base_lt0[0] == pytest.approx(1000.0 + 3.80, abs=1e-4)  # Left of eastbound = +North
    assert base_lt0[2] == pytest.approx(99.93 - 0.15, abs=1e-4)

    # SUBGRADE (-0.80 m) widens by 2 * 0.80 = 1.60 -> offset 5.10, Z = 99.13
    sg_rt0 = by_name["SUBGRADE-RT"].points[0]
    assert sg_rt0[0] == pytest.approx(1000.0 - 5.10, abs=1e-4)  # Right of eastbound = -North
    assert sg_rt0[2] == pytest.approx(99.93 - 0.80, abs=1e-4)
