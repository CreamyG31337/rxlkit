"""Synthetic tests for expanded RoadXML template instructions (Phase 1.2):
CrossSlopeAndOffset / DistanceAndSlope / SlopeAndVerticalDistance, one-sided ApplyTemplates, and CreateGap.
"""
from pathlib import Path
import pytest

from rxlkit import Corridor, Segment, build_rxl, channel_surface, tin, write_rxl


def _base_spec():
    return {
        "name": "TEST_ROAD",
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
                {"station": 130.0, "elevation": 100.3},
            ],
        },
    }


def test_cross_slope_and_ratio_round_trip(tmp_path: Path):
    spec = _base_spec()
    # Lane: 3.5 m at -2.0% -> v = -0.07; Foreslope: 1.6 m at -2H:1V (ratio=-2.0 -> -50%) -> v = -0.80
    tpl = [
        {"h": 3.5, "slope": -2.0, "code": "EOP"},
        {"h": 1.6, "ratio": -2.0, "code": "DITCH_IN"},
        {"h": 0.6, "v": 0.0, "code": "DITCH_OUT"},
    ]
    spec["templates"] = {
        "records": {"STD": tpl},
        "positions": [
            {"station": 100.0, "left": "STD", "right": "STD"},
            {"station": 130.0, "left": "STD", "right": "STD"},
        ],
    }
    rxl_path = tmp_path / "slope.rxl"
    xml_text = build_rxl(spec)
    assert "<CrossSlopeAndOffset>" in xml_text
    assert "<DistanceAndVerticalDistance>" in xml_text
    write_rxl(rxl_path, spec)

    cor = Corridor.load(rxl_path)
    lt = cor.side(100.0, "left")
    rt = cor.side(100.0, "R")
    assert lt[0] == pytest.approx((-3.5, 99.93), abs=1e-6)
    assert lt[1] == pytest.approx((-5.1, 99.13), abs=1e-6)
    assert lt[2] == pytest.approx((-5.7, 99.13), abs=1e-6)
    assert rt[0] == pytest.approx((+3.5, 99.93), abs=1e-6)

    surf = channel_surface(cor, step=5.0, name="SLOPE_TIN")
    assert tin.quality_ok(tin.quality(surf.points, surf.faces))


def test_one_sided_apply_templates(tmp_path: Path):
    """One-sided corridors (LeftSide or RightSide = None) load cleanly and produce valid TINs."""
    spec = _base_spec()
    spec["templates"] = {
        "records": {"R1": [{"h": 4.0, "slope": -2.0, "code": "EOP"}]},
        "positions": [
            {"station": 100.0, "left": None, "right": "R1"},
            {"station": 130.0, "left": None, "right": "R1"},
        ],
    }
    rxl_path = tmp_path / "onesided.rxl"
    write_rxl(rxl_path, spec)

    cor = Corridor.load(rxl_path)
    assert cor.extent == pytest.approx((100.0, 130.0), abs=1e-6)
    assert cor.side(115.0, "L") == []
    assert cor.side(115.0, "R") == [pytest.approx((4.0, 100.07), abs=1e-6)]
    # Column includes CL (0.0, z) so channel_surface builds a valid strip
    col = cor.column(115.0)
    assert len(col) == 2
    assert col[0] == pytest.approx((0.0, 100.15), abs=1e-6)

    surf = channel_surface(cor, step=5.0, name="RIGHT_ONLY")
    assert tin.quality_ok(tin.quality(surf.points, surf.faces))


def test_create_gap_flag_round_trip_and_interpolation(tmp_path: Path):
    spec = _base_spec()
    spec["templates"] = {
        "records": {
            "T0": [
                {"h": 3.5, "v": -0.07, "code": "EOP"},
                {"h": 1.0, "v": 0.0, "code": "GAP_END", "gap": True},
                {"h": 2.0, "slope": -2.0, "code": "PATH"},
            ],
            "T1": [
                {"h": 4.5, "v": -0.09, "code": "EOP"},
                {"h": 1.0, "v": 0.0, "code": "GAP_END", "gap": True},
                {"h": 2.0, "slope": -2.0, "code": "PATH"},
            ],
        },
        "positions": [
            {"station": 100.0, "left": "T0", "right": "T0"},
            {"station": 130.0, "left": "T1", "right": "T1"},
        ],
    }
    rxl_path = tmp_path / "gap.rxl"
    write_rxl(rxl_path, spec)
    cor = Corridor.load(rxl_path)

    L_mid, R_mid = cor.templates.at(115.0)
    assert isinstance(L_mid[0], Segment)
    assert L_mid[0].gap is False
    assert L_mid[1].gap is True
    assert L_mid[2].gap is False
    # Backwards-compatible 3-tuple unpacking
    code, h, v = L_mid[0]
    assert code == "EOP"
    assert h == pytest.approx(4.0, abs=1e-6)
    assert v == pytest.approx(-0.08, abs=1e-6)


def test_parse_alternative_slope_tags(tmp_path: Path):
    """Reader also accepts DistanceAndSlope and SlopeAndVerticalDistance tags."""
    spec = _base_spec()
    spec["templates"] = {
        "records": {"T": [{"h": 3.5, "v": -0.07, "code": "EOP"}]},
        "positions": [
            {"station": 100.0, "left": "T", "right": "T"},
            {"station": 130.0, "left": "T", "right": "T"},
        ],
    }
    xml_text = build_rxl(spec).replace(
        "<DistanceAndVerticalDistance>\n"
        "      <Code>EOP</Code>\n"
        "      <ApplySuperelevation>false</ApplySuperelevation>\n"
        "      <ApplyWidening>false</ApplyWidening>\n"
        "      <HorizontalDistance>3.50000000</HorizontalDistance>\n"
        "      <VerticalDistance>-0.07000000</VerticalDistance>\n"
        "      <ApplyRollover>false</ApplyRollover>\n"
        "      <RolloverGrade />\n"
        "      <CreateGap>false</CreateGap>\n"
        "    </DistanceAndVerticalDistance>",
        "<DistanceAndSlope>\n"
        "      <Code>EOP</Code>\n"
        "      <HorizontalDistance>3.5</HorizontalDistance>\n"
        "      <Slope>-2.0</Slope>\n"
        "    </DistanceAndSlope>\n"
        "    <SlopeAndVerticalDistance>\n"
        "      <Code>DITCH</Code>\n"
        "      <CrossSlope>-50.0</CrossSlope>\n"
        "      <VerticalDistance>-0.80</VerticalDistance>\n"
        "    </SlopeAndVerticalDistance>",
    )
    rxl_path = tmp_path / "alt_tags.rxl"
    rxl_path.write_text(xml_text, encoding="utf-8")

    cor = Corridor.load(rxl_path)
    rt = cor.side(100.0, "R")
    assert rt[0] == pytest.approx((3.5, 99.93), abs=1e-6)
    # -0.80 m at -50% -> h = 1.60 m -> cumulative offset = 5.10 m, z = 99.13
    assert rt[1] == pytest.approx((5.1, 99.13), abs=1e-6)


def test_slope_and_vertical_distance_build_round_trip(tmp_path: Path):
    """Builder emits <SlopeAndVerticalDistance> when v + slope/ratio is given without h."""
    spec = _base_spec()
    # Invert 4.0 m flat, then 1H:8V rock wall (ratio=0.125 -> 800%) rising 8.0 m -> h = 1.0 m,
    # then drop 0.8 m at -50% -> h = 1.6 m.
    tpl = [
        {"h": 4.0, "v": 0.0, "code": "TOE"},
        {"v": 8.0, "ratio": 0.125, "code": "WALL_TOP"},
        {"v": -0.8, "slope": -50.0, "code": "DITCH"},
    ]
    spec["templates"] = {
        "records": {"CH": tpl},
        "positions": [
            {"station": 100.0, "left": "CH", "right": "CH"},
            {"station": 130.0, "left": "CH", "right": "CH"},
        ],
    }
    xml_text = build_rxl(spec)
    assert xml_text.count("<SlopeAndVerticalDistance>") == 2
    rxl_path = tmp_path / "slope_elev.rxl"
    write_rxl(rxl_path, spec)

    cor = Corridor.load(rxl_path)
    rt = cor.side(100.0, "R")
    assert rt[0] == pytest.approx((4.0, 100.0), abs=1e-6)
    assert rt[1] == pytest.approx((5.0, 108.0), abs=1e-6)
    assert rt[2] == pytest.approx((6.6, 107.2), abs=1e-6)

    surf = channel_surface(cor, step=5.0, name="SLOPE_ELEV_TIN")
    assert tin.quality_ok(tin.quality(surf.points, surf.faces))


def test_target_elevation_with_slope_and_offset(tmp_path: Path):
    """Target 'elev' resolves against the vertical profile at each station (both with ratio and with h)."""
    spec = _base_spec()
    # Sloped CL: EL 100.0 at 100 -> EL 99.4 at 130 (-2% grade)
    spec["vertical"]["vpis"] = [
        {"station": 100.0, "elevation": 100.0},
        {"station": 130.0, "elevation": 99.4},
    ]
    tpl = [
        {"h": 4.0, "v": 0.0, "code": "TOE"},
        {"elev": 108.0, "ratio": 0.125, "code": "WALL_TOP"},  # 8.0 m rise @100 (h=1.0), 8.6 m rise @130 (h=1.075)
        {"h": 3.0, "elev": 108.3, "code": "BENCH_OUT"},       # +0.3 m across 3.0 m bench
    ]
    spec["templates"] = {
        "records": {"WALL": tpl},
        "positions": [
            {"station": 100.0, "left": "WALL", "right": "WALL"},
            {"station": 130.0, "left": "WALL", "right": "WALL"},
        ],
    }
    rxl_path = tmp_path / "target_elev.rxl"
    write_rxl(rxl_path, spec)

    cor = Corridor.load(rxl_path)
    r100 = cor.side(100.0, "R")
    r130 = cor.side(130.0, "R")
    assert r100[1] == pytest.approx((5.0, 108.0), abs=1e-6)
    assert r100[2] == pytest.approx((8.0, 108.3), abs=1e-6)
    assert r130[1] == pytest.approx((5.075, 108.0), abs=1e-6)
    assert r130[2] == pytest.approx((8.075, 108.3), abs=1e-6)

    surf = channel_surface(cor, step=5.0, name="TARGET_ELEV_TIN")
    assert tin.quality_ok(tin.quality(surf.points, surf.faces))


def test_native_sideslope_xml_round_trip(tmp_path: Path):
    """Without daylight={...}, 'sideslope': True emits native <SideSlope> RoadXML tags and round-trips."""
    spec = _base_spec()
    spec["templates"] = {
        "records": {
            "L_TPL": [
                {"h": 3.5, "slope": -2.0, "code": "EOP"},
                {"sideslope": True, "cut_ratio": 2.0, "fill_ratio": 2.5, "cut_ditch_width": 1.2, "code": "CATCH"},
            ],
            "R_TPL": [
                {"h": 3.5, "slope": -2.0, "code": "EOP"},
                {"sideslope": True, "cut_slope": 100.0, "fill_slope": -50.0, "ditch_width": 0.5, "code": "CATCH"},
            ],
        },
        "positions": [
            {"station": 100.0, "left": "L_TPL", "right": "R_TPL"},
            {"station": 130.0, "left": "L_TPL", "right": "R_TPL"},
        ],
    }
    xml_text = build_rxl(spec)
    assert xml_text.count("<SideSlope>") == 2
    assert "<CutSlope>50.00000000</CutSlope>" in xml_text
    assert "<FillSlope>-40.00000000</FillSlope>" in xml_text
    assert "<CutDitchWidth>1.20000000</CutDitchWidth>" in xml_text

    rxl_path = tmp_path / "native_ss.rxl"
    write_rxl(rxl_path, spec)
    cor = Corridor.load(rxl_path)
    lt_segs, rt_segs = cor.templates.at(115.0)
    assert lt_segs[1].code == "CATCH"
    assert lt_segs[1].cut_slope == pytest.approx(50.0, abs=1e-6)
    assert lt_segs[1].fill_slope == pytest.approx(-40.0, abs=1e-6)
    assert lt_segs[1].cut_ditch_width == pytest.approx(1.2, abs=1e-6)
    assert rt_segs[1].cut_slope == pytest.approx(100.0, abs=1e-6)
    assert rt_segs[1].fill_slope == pytest.approx(-50.0, abs=1e-6)
    assert rt_segs[1].cut_ditch_width == pytest.approx(0.5, abs=1e-6)


def test_slope_elev_and_sideslope_zero_validation():
    spec = _base_spec()
    spec["templates"] = {
        "records": {"BAD": [{"v": 2.0, "slope": 0.0, "code": "X"}]},
        "positions": [{"station": 100.0, "left": "BAD", "right": "BAD"}],
    }
    with pytest.raises(ValueError, match="slope cannot be zero"):
        build_rxl(spec)

    spec["templates"]["records"]["BAD"] = [{"sideslope": True, "cut_ratio": 0.0, "code": "X"}]
    with pytest.raises(ValueError, match="cut_ratio cannot be zero"):
        build_rxl(spec)
