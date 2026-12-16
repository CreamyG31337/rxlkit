"""Synthetic tests for Phase 2.2: superelevation, widening, shoulder rollover, and CSV slope tables."""
from pathlib import Path
import pytest

from rxlkit import (
    Corridor,
    SuperelevationTable,
    channel_surface,
    load_slope_table,
    save_slope_table,
    tin,
    write_rxl,
)


def _banked_spec():
    return {
        "name": "BANKED_RD",
        "station_interval": 5.0,
        "horizontal": {
            "start_station": 100.0,
            "pis": [
                {"north": 1000.0, "east": 2000.0},
                {"north": 1000.0, "east": 2060.0},
            ],
        },
        "vertical": {
            "vpis": [
                {"station": 100.0, "elevation": 100.0},
                {"station": 160.0, "elevation": 100.0},
            ],
        },
        "templates": {
            "records": {
                "LANE": [
                    {
                        "h": 3.5,
                        "slope": -2.0,
                        "code": "EOP",
                        "apply_superelevation": True,
                        "apply_widening": True,
                    },
                    {
                        "h": 1.5,
                        "slope": -4.0,
                        "code": "SHLD",
                        "apply_rollover": True,
                        "rollover_grade": 7.0,
                    },
                ],
            },
            "positions": [
                {"station": 100.0, "left": "LANE", "right": "LANE"},
                {"station": 160.0, "left": "LANE", "right": "LANE"},
            ],
        },
        "superelevation": [
            {"station": 100.0, "left_slope": -2.0, "right_slope": -2.0, "left_widening": 0.0, "right_widening": 0.0},
            {"station": 120.0, "left_slope": 6.0,  "right_slope": -6.0, "left_widening": 0.0, "right_widening": 0.5},
            {"station": 140.0, "left_slope": 6.0,  "right_slope": -6.0, "left_widening": 0.0, "right_widening": 0.5},
            {"station": 160.0, "left_slope": -2.0, "right_slope": -2.0, "left_widening": 0.0, "right_widening": 0.0},
        ],
    }


def test_superelevation_widening_and_rollover_round_trip(tmp_path: Path):
    rxl_path = tmp_path / "banked.rxl"
    write_rxl(rxl_path, _banked_spec())

    cor = Corridor.load(rxl_path)
    assert len(cor.superelevation) == 4

    # Sta 100 (normal crown -2% both sides, no widening):
    # EOP at +-3.5 m, Z = 100 - 0.07 = 99.93; shoulder at -4% (|(-4) - (-2)| = 2% <= 7% rollover -> unchanged)
    lt_100 = cor.side(100.0, "L")
    rt_100 = cor.side(100.0, "R")
    assert lt_100[0] == pytest.approx((-3.5, 99.93), abs=1e-5)
    assert lt_100[1] == pytest.approx((-5.0, 99.87), abs=1e-5)
    assert rt_100[0] == pytest.approx((+3.5, 99.93), abs=1e-5)

    # Sta 130 (full super: left +6%, right -6% + 0.5 m widening -> right lane width = 4.0 m):
    # Left EOP: (-3.5, 100 + 3.5*0.06 = 100.21)
    # Left shoulder nominal -4% vs +6% lane -> 10% break > 7% rollover -> clamped to +6% - 7% = -1%!
    #   Left shoulder Z = 100.21 + 1.5*(-0.01) = 100.195
    lt_130 = cor.side(130.0, "L")
    assert lt_130[0] == pytest.approx((-3.5, 100.21), abs=1e-5)
    assert lt_130[1] == pytest.approx((-5.0, 100.195), abs=1e-5)

    # Right EOP: width = 3.5 + 0.5 = 4.0 m, Z = 100 + 4.0*(-0.06) = 99.76
    # Right shoulder -4% vs -6% lane -> 2% break <= 7% rollover -> stays -4% (Z = 99.76 - 0.06 = 99.70)
    rt_130 = cor.side(130.0, "R")
    assert rt_130[0] == pytest.approx((+4.0, 99.76), abs=1e-5)
    assert rt_130[1] == pytest.approx((+5.5, 99.70), abs=1e-5)

    # Sta 110 (halfway through transition: left +2%, right -4%, right widening +0.25 m -> width 3.75 m)
    lt_110 = cor.side(110.0, "L")
    rt_110 = cor.side(110.0, "R")
    assert lt_110[0] == pytest.approx((-3.5, 100.07), abs=1e-5)
    assert rt_110[0] == pytest.approx((+3.75, 99.85), abs=1e-5)

    # Resulting TIN passes quality checks
    surf = channel_surface(cor, step=5.0, name="BANKED_TIN")
    assert tin.quality_ok(tin.quality(surf.points, surf.faces))


def test_shareable_slope_table_csv_round_trip(tmp_path: Path):
    csv_path = tmp_path / "slopes.csv"
    rows = [
        {"station": 100.0, "left_slope": -2.0, "right_slope": -2.0, "left_widening": 0.0, "right_widening": 0.0},
        {"station": 125.0, "left_slope": 5.0,  "right_slope": -5.0, "left_widening": 0.0, "right_widening": 0.4},
    ]
    save_slope_table(csv_path, rows)
    loaded = load_slope_table(csv_path)
    assert len(loaded) == 2
    assert loaded[1]["station"] == pytest.approx(125.0)
    assert loaded[1]["left_slope"] == pytest.approx(5.0)
    assert loaded[1]["right_widening"] == pytest.approx(0.4)

    # Also test formatted station strings (e.g. 0+100.00)
    csv_fmt = tmp_path / "slopes_fmt.csv"
    csv_fmt.write_text(
        "station,left_slope,right_slope,left_widening,right_widening\n"
        "0+100.00,-2.0,-2.0,0,0\n"
        "0+150.00,4.0,-4.0,0.2,0.0\n",
        encoding="utf-8",
    )
    tbl = SuperelevationTable(load_slope_table(csv_fmt))
    ls, rs, lw, rw = tbl.at(125.0)
    assert ls == pytest.approx(1.0)
    assert rs == pytest.approx(-3.0)
    assert lw == pytest.approx(0.1)
    assert rw == pytest.approx(0.0)
