"""Synthetic tests for Phase 2.1: pure-NumPy SideSlope daylighting (rxlkit.daylight)."""
from pathlib import Path
import numpy as np
import pytest

from rxlkit import (
    Corridor,
    Surface,
    TinSampler,
    build_rxl,
    channel_surface,
    daylight_section,
    tin,
    write_rxl,
)


def _planar_tin(name, n_lo, n_hi, e_lo, e_hi, z_fn):
    """Build a 2-triangle planar TIN over [n_lo, n_hi] x [e_lo, e_hi]."""
    pts = np.array([
        [n_lo, e_lo, z_fn(n_lo, e_lo)],
        [n_lo, e_hi, z_fn(n_lo, e_hi)],
        [n_hi, e_hi, z_fn(n_hi, e_hi)],
        [n_hi, e_lo, z_fn(n_hi, e_lo)],
    ], dtype=float)
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=int)
    return Surface(name=name, points=pts, faces=faces)


def _eastbound_spec():
    return {
        "name": "DL_ROAD",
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


def test_tin_sampler_scalar_and_array():
    surf = _planar_tin("OG", 950.0, 1050.0, 1950.0, 2100.0, lambda n, e: 100.0 + 0.1 * (n - 1000.0))
    s = TinSampler(surf)
    assert s(1010.0, 2020.0) == pytest.approx(101.0, abs=1e-6)
    assert np.isnan(s(1200.0, 2020.0))
    vals = s(np.array([1000.0, 1020.0, 1200.0]), np.array([2000.0, 2010.0, 2010.0]))
    assert vals[0] == pytest.approx(100.0, abs=1e-6)
    assert vals[1] == pytest.approx(102.0, abs=1e-6)
    assert np.isnan(vals[2])


def test_daylight_cut_rock_bench_and_fill(tmp_path: Path):
    """Left side is in rock+overburden cut (1H:8V to rock @ 104 -> 3 m rock bench -> 2H:1V to OG @ 106).
    Right side is in fill (2H:1V down to OG @ 98)."""
    og = _planar_tin("OG", 940.0, 1060.0, 1980.0, 2060.0, lambda n, e: 106.0 if n >= 1000.0 else 98.0)
    # Use two separate clean planar TINs: left ground = 106, right ground = 98 via a sloped surface:
    # Actually make OG cleanly flat 106 for rock+OB cut test, and separate flat 98 for fill test!
    og_cut = _planar_tin("OG_CUT", 940.0, 1060.0, 1980.0, 2060.0, lambda n, e: 106.0)
    rock = _planar_tin("ROCK", 940.0, 1060.0, 1980.0, 2060.0, lambda n, e: 104.0)
    og_fill = _planar_tin("OG_FILL", 940.0, 1060.0, 1980.0, 2060.0, lambda n, e: 98.0)

    spec = _eastbound_spec()
    spec["templates"] = {
        "records": {"S": [{"h": 3.5, "v": 0.0, "code": "EOP"}]},
        "positions": [
            {"station": 100.0, "left": "S", "right": "S"},
            {"station": 140.0, "left": "S", "right": "S"},
        ],
    }
    rxl_path = tmp_path / "al.rxl"
    write_rxl(rxl_path, spec)
    al = Corridor.load(rxl_path).alignment

    # Cut: hinge at (-3.5, 100.0) -> 1H:8V climbs 4.0 m in 0.50 m H to TOR (104.0)
    # -> 3.0 m rock bench along 104.0 -> 2H:1V climbs 2.0 m in 4.00 m H to OG (106.0)
    segs, status = daylight_section(
        al, 120.0, "L", -3.5, 100.0, og_cut,
        cut_ratio=2.0, rock_surface=rock, rock_cut_ratio=0.125, rock_bench_width=3.0,
    )
    assert status == "CUT_ROCK_BENCH_OB"
    assert [s.code for s in segs] == ["TOR", "ROCK_BENCH", "CATCH_CUT"]
    assert segs[0].h == pytest.approx(0.50, abs=1e-3)
    assert segs[0].v == pytest.approx(4.00, abs=1e-3)
    assert segs[1].h == pytest.approx(3.00, abs=1e-3)
    assert segs[1].v == pytest.approx(0.00, abs=1e-3)
    assert segs[2].h == pytest.approx(4.00, abs=1e-3)
    assert segs[2].v == pytest.approx(2.00, abs=1e-3)

    # Fill: hinge at (+3.5, 100.0) -> 2H:1V drops 2.0 m in 4.00 m H to OG (98.0)
    f_segs, f_status = daylight_section(al, 120.0, "R", +3.5, 100.0, og_fill, fill_ratio=2.0)
    assert f_status == "FILL"
    assert len(f_segs) == 1
    assert f_segs[0].code == "CATCH_FILL"
    assert f_segs[0].h == pytest.approx(4.00, abs=1e-3)
    assert f_segs[0].v == pytest.approx(-2.00, abs=1e-3)


def test_daylight_priority_design_surface_flush_tie(tmp_path: Path):
    """Adjacent design pad at EL 100.0 starting 0.5 m left of EOP overrides OG @ 106 and rock @ 104."""
    og = _planar_tin("OG", 940.0, 1060.0, 1980.0, 2060.0, lambda n, e: 106.0)
    rock = _planar_tin("ROCK", 940.0, 1060.0, 1980.0, 2060.0, lambda n, e: 104.0)
    pad = _planar_tin("PAD", 1004.0, 1030.0, 1980.0, 2060.0, lambda n, e: 100.0)  # starts at N=1004 = off -4.0

    spec = _eastbound_spec()
    spec["templates"] = {
        "records": {"S": [{"h": 3.5, "v": 0.0, "code": "EOP"}]},
        "positions": [
            {"station": 100.0, "left": "S", "right": "S"},
            {"station": 140.0, "left": "S", "right": "S"},
        ],
    }
    rxl_path = tmp_path / "al.rxl"
    write_rxl(rxl_path, spec)
    al = Corridor.load(rxl_path).alignment

    segs, status = daylight_section(
        al, 120.0, "L", -3.5, 100.0, og,
        rock_surface=rock, priority_surfaces=[pad],
    )
    assert status == "AT_GRADE"
    assert len(segs) == 1
    assert segs[0].code == "CATCH_DESIGN"
    assert segs[0].h == pytest.approx(0.50, abs=0.11)
    assert segs[0].v == pytest.approx(0.0, abs=1e-4)


def test_build_rxl_with_sideslope_daylight_round_trip(tmp_path: Path):
    """End-to-end write_rxl(..., daylight=...) resolves sideslope templates into a valid TIN."""
    og = _planar_tin("OG", 940.0, 1060.0, 1980.0, 2060.0, lambda n, e: 102.0)
    spec = _eastbound_spec()
    spec["templates"] = {
        "records": {
            "STD": [
                {"h": 3.5, "slope": -2.0, "code": "EOP"},
                {"sideslope": True, "cut_ratio": 2.0, "fill_ratio": 2.0},
            ],
        },
        "positions": [
            {"station": 100.0, "left": "STD", "right": "STD"},
            {"station": 140.0, "left": "STD", "right": "STD"},
        ],
    }
    rxl_path = tmp_path / "daylighted.rxl"
    write_rxl(rxl_path, spec, daylight={"target_surface": og, "step": 10.0})

    cor = Corridor.load(rxl_path)
    rt = cor.side(120.0, "R")
    # EOP at (3.5, 99.93) -> 2H:1V cut climbs 2.07 m in 4.14 m -> outer edge at (7.64, 102.0)
    assert rt[-1] == pytest.approx((7.64, 102.0), abs=1e-2)

    surf = channel_surface(cor, step=5.0, name="DL_TIN")
    assert tin.quality_ok(tin.quality(surf.points, surf.faces))


def test_roadxml_parses_sideslope_element(tmp_path: Path):
    """Corridor.load parses TBC <SideSlope> XML elements without raising NotImplementedError."""
    spec = _eastbound_spec()
    spec["templates"] = {
        "records": {"S": [{"h": 3.5, "v": -0.07, "code": "EOP"}]},
        "positions": [
            {"station": 100.0, "left": "S", "right": "S"},
            {"station": 140.0, "left": "S", "right": "S"},
        ],
    }
    xml_text = build_rxl(spec).replace(
        "  </TemplateRecord>",
        "    <SideSlope>\n"
        "      <Code>CATCH</Code>\n"
        "      <CutSlope>50.0</CutSlope>\n"
        "      <FillSlope>-50.0</FillSlope>\n"
        "      <CutDitchWidth>0.6</CutDitchWidth>\n"
        "    </SideSlope>\n"
        "  </TemplateRecord>",
    )
    rxl_path = tmp_path / "tbc_ss.rxl"
    rxl_path.write_text(xml_text, encoding="utf-8")

    cor = Corridor.load(rxl_path)
    L, _ = cor.templates.at(120.0)
    assert L[-1].code == "CATCH"
    assert getattr(L[-1], "cut_slope", None) == pytest.approx(50.0)
    assert getattr(L[-1], "fill_slope", None) == pytest.approx(-50.0)
    assert getattr(L[-1], "cut_ditch_width", None) == pytest.approx(0.6)
