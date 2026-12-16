"""Synthetic tests for Phase 3.3: curve-adjusted corridor earthwork & strata volumes."""
import csv
import math
from pathlib import Path
import numpy as np
import pytest

from rxlkit import (
    Corridor,
    Surface,
    cli,
    corridor_earthwork,
    write_earthwork_csv,
    write_rxl,
    write_surfaces,
)


def _flat_tin(name, z, n_lo=900.0, n_hi=1200.0, e_lo=1900.0, e_hi=2200.0):
    pts = np.array([
        [n_lo, e_lo, z],
        [n_lo, e_hi, z],
        [n_hi, e_hi, z],
        [n_hi, e_lo, z],
    ], dtype=float)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    return Surface(name=name, points=pts, faces=faces)


def test_straight_earthwork_and_strata_exact(tmp_path: Path):
    """40 m straight road, 10 m wide (-5..+5) at EL 100.0, OG at EL 103.0, ROCK at EL 101.0:
    Total cut = 40 * 10 * 3.0 = 1200 m3 -> OVERBURDEN = 800 m3, ROCK = 400 m3."""
    spec = {
        "name": "STR_EW",
        "station_interval": 5.0,
        "horizontal": {
            "start_station": 100.0,
            "pis": [{"north": 1000.0, "east": 2000.0}, {"north": 1000.0, "east": 2040.0}],
        },
        "vertical": {
            "vpis": [{"station": 100.0, "elevation": 100.0}, {"station": 140.0, "elevation": 100.0}],
        },
        "templates": {
            "records": {"W": [{"h": 5.0, "v": 0.0, "code": "EOP"}]},
            "positions": [{"station": 100.0, "both": "W"}, {"station": 140.0, "both": "W"}],
        },
    }
    rxl_path = tmp_path / "str.rxl"
    write_rxl(rxl_path, spec)
    cor = Corridor.load(rxl_path)

    og = _flat_tin("OG", 103.0)
    rock = _flat_tin("ROCK", 101.0)
    res = corridor_earthwork(
        cor, og, step=5.0, offset_step=0.5, strata=[("ROCK", rock)], cut_factor=1.15, fill_factor=0.90,
    )
    t = res["totals"]
    assert t["cut_vol"] == pytest.approx(1200.0, abs=1e-3)
    assert t["fill_vol"] == pytest.approx(0.0, abs=1e-6)
    assert t["cut_adj"] == pytest.approx(1200.0 * 1.15, abs=1e-2)
    assert t["strata_vols"]["OVERBURDEN"] == pytest.approx(800.0, abs=1e-3)
    assert t["strata_vols"]["ROCK"] == pytest.approx(400.0, abs=1e-3)
    assert sum(t["strata_vols"].values()) == pytest.approx(t["cut_vol"], abs=1e-3)


def test_pappus_curve_adjustment_on_90_deg_arc(tmp_path: Path):
    """One-sided right-only cut (offset 0..+10 m, depth 2.0 m) on a 90 deg right-turn arc of R=40 m:
    Inside-of-curve centroid is at R_c = 40 - 5 = 35 m.
    Exact 3D swept volume = (pi/2) * (10 * 2) * 35 = 1099.557 m3 (vs unadjusted 40*pi/2 * 20 = 1256.637 m3)."""
    R = 40.0
    spec = {
        "name": "CURVE_EW",
        "station_interval": 2.0,
        "horizontal": {
            "start_station": 0.0,
            "pis": [
                {"north": 1000.0, "east": 2000.0},
                {"north": 1040.0, "east": 2000.0, "radius": R},
                {"north": 1040.0, "east": 2040.0},
            ],
        },
        "vertical": {
            "vpis": [{"station": 0.0, "elevation": 100.0}, {"station": R * math.pi / 2.0, "elevation": 100.0}],
        },
        "templates": {
            "records": {"R_ONLY": [{"h": 10.0, "v": 0.0, "code": "EOP"}]},
            "positions": [
                {"station": 0.0, "left": None, "right": "R_ONLY"},
                {"station": R * math.pi / 2.0, "left": None, "right": "R_ONLY"},
            ],
        },
    }
    rxl_path = tmp_path / "curve.rxl"
    write_rxl(rxl_path, spec)
    cor = Corridor.load(rxl_path)
    og = _flat_tin("OG", 102.0)

    res_adj = corridor_earthwork(cor, og, step=2.0, offset_step=0.5, curve_adjust=True)
    res_raw = corridor_earthwork(cor, og, step=2.0, offset_step=0.5, curve_adjust=False)

    exact_3d = (math.pi / 2.0) * (10.0 * 2.0) * (R - 5.0)
    unadj_2d = (math.pi / 2.0) * (10.0 * 2.0) * R
    assert res_adj["totals"]["cut_vol"] == pytest.approx(exact_3d, rel=1e-3)
    assert res_raw["totals"]["cut_vol"] == pytest.approx(unadj_2d, rel=1e-3)


def test_earthwork_csv_and_cli(tmp_path: Path):
    spec = {
        "name": "CLI_EW",
        "station_interval": 5.0,
        "horizontal": {
            "start_station": 0.0,
            "pis": [{"north": 1000.0, "east": 2000.0}, {"north": 1000.0, "east": 2020.0}],
        },
        "vertical": {
            "vpis": [{"station": 0.0, "elevation": 100.0}, {"station": 20.0, "elevation": 100.0}],
        },
        "templates": {
            "records": {"W": [{"h": 4.0, "v": 0.0, "code": "EOP"}]},
            "positions": [{"station": 0.0, "both": "W"}, {"station": 20.0, "both": "W"}],
        },
    }
    rxl_path = tmp_path / "cli.rxl"
    og_xml = tmp_path / "og.xml"
    rk_xml = tmp_path / "rk.xml"
    out_csv = tmp_path / "ew.csv"
    write_rxl(rxl_path, spec)
    write_surfaces(og_xml, [_flat_tin("OG", 102.0)])
    write_surfaces(rk_xml, [_flat_tin("ROCK", 100.5)])

    rc = cli.main([
        "earthwork", str(rxl_path), str(og_xml),
        "--strata", f"ROCK:{rk_xml}",
        "--step", "5.0", "-o", str(out_csv),
    ])
    assert rc == 0
    assert out_csv.exists()
    with open(out_csv, "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 5
    # 20 m * 8 m * 2.0 m = 320 m3 total cut (OVERBURDEN 240, ROCK 80)
    assert float(rows[-1]["cut_cum"]) == pytest.approx(320.0, abs=1e-2)
    assert "cut_vol_ROCK" in rows[0]
