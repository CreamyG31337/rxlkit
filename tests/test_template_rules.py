"""Synthetic unit tests for Surface draping and Conditional template instructions."""
from pathlib import Path
import numpy as np
import pytest

from rxlkit import Corridor, Surface, build_rxl, channel_surface, tin, write_rxl


def _grid_surface(name, n_vals, e_vals, z_fn):
    """Build a synthetic LandXML Surface on a regular (N, E) grid."""
    N, E = np.meshgrid(n_vals, e_vals, indexing="ij")
    Z = z_fn(N, E)
    pts = np.column_stack([N.ravel(), E.ravel(), Z.ravel()])
    ni, nj = N.shape
    faces = []
    for i in range(ni - 1):
        for j in range(nj - 1):
            a = i * nj + j
            b = a + 1
            c = a + nj
            d = c + 1
            faces.append((a, b, d))
            faces.append((a, d, c))
    return Surface(name, pts, np.array(faces, dtype=int))


def _base_spec():
    # Straight east-running alignment: N=1000, E=2000..2040 (Sta 100..140)
    # Right side = south (-N), Left side = north (+N)
    return {
        "name": "TEST_RULES",
        "station_interval": 10.0,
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
                {"station": 140.0, "elevation": 100.0},
            ],
        },
    }


def test_surface_drape_to_offset_and_shift(tmp_path: Path):
    """Surface instruction drapes template nodes onto a sloped bedrock TIN with optional offset_z."""
    # Sloped bedrock: Z = 102.0 + 0.1 * (1000 - N)  -> on right side (south, N = 1000 - off), Z = 102 + 0.1 * off
    bedrock = _grid_surface(
        "BEDROCK",
        np.linspace(970.0, 1030.0, 13),
        np.linspace(1990.0, 2050.0, 13),
        lambda n, e: 102.0 + 0.1 * (1000.0 - n),
    )
    spec = _base_spec()
    spec["templates"] = {
        "records": {
            "T": [
                {"h": 4.0, "v": 0.0, "code": "TOE"},
                {"surface": "BEDROCK", "to_offset": 10.0, "sample_step": 2.0, "offset_z": -0.2, "code": "BDRK"},
            ]
        },
        "positions": [
            {"station": 100.0, "left": None, "right": "T"},
            {"station": 140.0, "left": None, "right": "T"},
        ],
    }
    rxl_path = tmp_path / "drape.rxl"
    write_rxl(rxl_path, spec, surfaces={"BEDROCK": bedrock}, surface_step=10.0)

    cor = Corridor.load(rxl_path)
    rt = cor.side(120.0, "R")
    # TOE at (4.0, 100.0), then draped at offsets 6.0, 8.0, 10.0 with Z = (102 + 0.1*off) - 0.2
    assert rt[0] == pytest.approx((4.0, 100.0), abs=1e-6)
    assert rt[1] == pytest.approx((6.0, 102.4), abs=1e-5)
    assert rt[2] == pytest.approx((8.0, 102.6), abs=1e-5)
    assert rt[3] == pytest.approx((10.0, 102.8), abs=1e-5)

    surf = channel_surface(cor, step=10.0, name="DRAPE_TIN")
    assert tin.quality_ok(tin.quality(surf.points, surf.faces))


def test_conditional_cut_vs_fill_and_rock_cut(tmp_path: Path):
    """Conditional switches template geometry per station based on cut/fill and rock vs overburden."""
    # Ground rises from EL 95 (fill) at E=2000 (Sta 100) to EL 107 (cut) at E=2040 (Sta 140)
    # Rock is at EL 94 (E=2000..2020) and rises to EL 104 at E=2040 (rock cut at Sta 140, overburden cut at Sta 125)
    gnd = _grid_surface(
        "OG",
        np.linspace(970.0, 1030.0, 7),
        np.linspace(1990.0, 2050.0, 13),
        lambda n, e: 95.0 + 0.3 * (e - 2000.0),  # Sta 100: 95, Sta 120: 101, Sta 130: 104, Sta 140: 107
    )
    rk = _grid_surface(
        "ROCK",
        np.linspace(970.0, 1030.0, 7),
        np.linspace(1990.0, 2050.0, 13),
        lambda n, e: 92.0 + 0.3 * (e - 2000.0),  # Sta 100: 92, Sta 120: 98, Sta 130: 101, Sta 140: 104
    )

    spec = _base_spec()
    spec["templates"] = {
        "records": {
            "COND": [
                {"h": 4.0, "v": 0.0, "code": "SHLD"},
                {
                    "conditional": True,
                    "when": "rock_cut",
                    "surface": "OG",
                    "rock_surface": "ROCK",
                    "then": [
                        {"v": 4.0, "ratio": 0.125, "code": "ROCK_WALL"},  # h=0.5, z=104
                        {"h": 3.0, "v": 0.0, "code": "BENCH"},            # h=3.5, z=104
                    ],
                    "else": [
                        {
                            "conditional": True,
                            "when": "cut",
                            "surface": "OG",
                            "then": [{"h": 4.0, "ratio": 2.0, "code": "OVB_CUT"}],    # h=8.0, z=102
                            "else": [{"h": 4.0, "ratio": -2.0, "code": "FILL_SLP"}],  # h=8.0, z=98
                        }
                    ],
                },
            ]
        },
        "positions": [
            {"station": 100.0, "left": None, "right": "COND"},
            {"station": 140.0, "left": None, "right": "COND"},
        ],
    }

    rxl_path = tmp_path / "cond.rxl"
    write_rxl(rxl_path, spec, surfaces={"OG": gnd, "ROCK": rk}, surface_step=10.0)
    cor = Corridor.load(rxl_path)

    # Sta 100: ground=95 < 100 -> fill branch (FILL_SLP at offset 8.0, EL 98.0)
    assert cor.side(100.0, "R")[-1] == pytest.approx((8.0, 98.0), abs=1e-6)
    # Sta 120: ground=101 > 100, rock=98 < 100 -> overburden cut branch (OVB_CUT at offset 8.0, EL 102.0)
    assert cor.side(120.0, "R")[-1] == pytest.approx((8.0, 102.0), abs=1e-6)
    # Sta 140: ground=107, rock=104 > 100 -> rock_cut branch (ROCK_WALL @ 4.5, 104; BENCH @ 7.5, 104)
    r140 = cor.side(140.0, "R")
    assert r140[1] == pytest.approx((4.5, 104.0), abs=1e-6)
    assert r140[2] == pytest.approx((7.5, 104.0), abs=1e-6)


def test_conditional_station_between_and_fill_gt(tmp_path: Path):
    """Station-based conditionals work without any surface, and fill_gt triggers guardrail widening."""
    gnd = _grid_surface(
        "OG",
        np.linspace(970.0, 1030.0, 7),
        np.linspace(1990.0, 2050.0, 13),
        lambda n, e: np.where(e < 2020.0, 95.0, 99.0),  # Sta 100..110: 5 m fill; Sta 130..140: 1 m fill
    )
    spec = _base_spec()
    spec["templates"] = {
        "records": {
            "T": [
                {"h": 3.5, "v": 0.0, "code": "EOP"},
                {
                    "conditional": True,
                    "when": "fill_gt",
                    "surface": "OG",
                    "threshold": 3.0,
                    "then": [{"h": 1.5, "v": 0.0, "code": "BARRIER_SHLD"}],
                    "else": [{"h": 0.5, "v": 0.0, "code": "STD_SHLD"}],
                },
            ]
        },
        "positions": [
            {"station": 100.0, "left": None, "right": "T"},
            {"station": 140.0, "left": None, "right": "T"},
        ],
    }
    rxl_path = tmp_path / "fill_gt.rxl"
    write_rxl(rxl_path, spec, surfaces={"OG": gnd}, surface_step=10.0)
    cor = Corridor.load(rxl_path)
    # Sta 100 has 5 m fill > 3 m -> 3.5 + 1.5 = 5.0 m
    assert cor.side(100.0, "R")[-1] == pytest.approx((5.0, 100.0), abs=1e-6)
    # Sta 140 has 1 m fill <= 3 m -> 3.5 + 0.5 = 4.0 m
    assert cor.side(140.0, "R")[-1] == pytest.approx((4.0, 100.0), abs=1e-6)
