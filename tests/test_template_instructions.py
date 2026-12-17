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


def test_slope_slope_two_nodes_and_v_ditch(tmp_path: Path):
    """Slope/Slope solves the exact 2D intersection of two slopes (previous node + explicit anchor or node code)."""
    spec = _base_spec()
    # Flat CL EL 100.0 at Sta 100:
    # 1) SHOULDER at h=4.0, z=100.0
    # 2) DITCH_BOT: from SHOULDER (4.0, 100.0) at -50% (-2H:1V) intersecting anchor (10.0, 100.0) at +50% (+2H:1V)
    #    Lines: z = 100 - 0.5*(h - 4) and z = 100 + 0.5*(h - 10) -> h* = 7.0, z* = 98.5
    # 3) Backslope up to (10.0, 100.0)
    tpl = [
        {"h": 4.0, "v": 0.0, "code": "SHLD"},
        {"slope_slope": True, "ratio1": -2.0, "to_offset": 10.0, "to_v": 0.0, "ratio2": 2.0, "code": "DITCH_BOT"},
        {"h": 3.0, "v": 1.5, "code": "BACKSLOPE"},
    ]
    spec["templates"] = {
        "records": {"DITCH": tpl},
        "positions": [
            {"station": 100.0, "left": "DITCH", "right": "DITCH"},
            {"station": 130.0, "left": "DITCH", "right": "DITCH"},
        ],
    }
    rxl_path = tmp_path / "slope_slope.rxl"
    write_rxl(rxl_path, spec)

    cor = Corridor.load(rxl_path)
    rt = cor.side(100.0, "R")
    assert rt[0] == pytest.approx((4.0, 100.0), abs=1e-6)
    assert rt[1] == pytest.approx((7.0, 98.5), abs=1e-6)
    assert rt[2] == pytest.approx((10.0, 100.0), abs=1e-6)

    surf = channel_surface(cor, step=5.0, name="SLOPE_SLOPE_TIN")
    assert tin.quality_ok(tin.quality(surf.points, surf.faces))


def test_slope_slope_by_node_code_and_target_elev(tmp_path: Path):
    """Slope/Slope supports referencing an earlier node by code ('CL') and per-station 'to_elev'."""
    spec = _base_spec()
    # Sloped CL: EL 100.0 at 100 -> EL 103.0 at 130
    spec["vertical"]["vpis"] = [
        {"station": 100.0, "elevation": 100.0},
        {"station": 130.0, "elevation": 103.0},
    ]
    # Node 1 = EOP at (4.0, z_cl) going down at -50% (m1=-0.5)
    # Node 2 = (10.0, EL 104.0) going down-left at +50% (m2=+0.5)
    # At Sta 100 (z_cl=100): (104-100) + (-0.5)*4 - 0.5*10 = 4 - 2 - 5 = -3; /(-1) -> h*=3.0? Wait:
    # Let's check: z1 = 100 - 0.5*(h - 4), z2 = 104 + 0.5*(h - 10) -> 100 - 0.5h + 2 = 104 + 0.5h - 5 -> 102 - 0.5h = 99 + 0.5h -> h* = 3.0!
    # Use to_offset=12.0, to_elev=102.0 -> at Sta 100: 102 - 0.5h = 102 + 0.5h - 6 -> h* = 6.0, z* = 99.0
    # At Sta 130 (z_cl=103): 105 - 0.5h = 96 + 0.5h -> h* = 9.0, z* = 100.5
    tpl = [
        {"h": 4.0, "v": 0.0, "code": "EOP"},
        {"slope_slope": True, "from_code": "EOP", "slope1": -50.0,
         "to_offset": 12.0, "to_elev": 102.0, "slope2": 50.0, "code": "INT"},
    ]
    spec["templates"] = {
        "records": {"T": tpl},
        "positions": [
            {"station": 100.0, "left": "T", "right": "T"},
            {"station": 130.0, "left": "T", "right": "T"},
        ],
    }
    rxl_path = tmp_path / "ss_elev.rxl"
    write_rxl(rxl_path, spec)

    cor = Corridor.load(rxl_path)
    assert cor.side(100.0, "R")[1] == pytest.approx((6.0, 99.0), abs=1e-6)
    assert cor.side(130.0, "R")[1] == pytest.approx((9.0, 100.5), abs=1e-6)


def test_slope_slope_parallel_raises():
    spec = _base_spec()
    spec["templates"] = {
        "records": {
            "BAD": [
                {"h": 4.0, "v": 0.0, "code": "EOP"},
                {"slope_slope": True, "slope1": -50.0, "to_code": "CL", "slope2": -50.0, "code": "X"},
            ]
        },
        "positions": [{"station": 100.0, "left": "BAD", "right": "BAD"}],
    }
    with pytest.raises(ValueError, match="parallel slopes"):
        build_rxl(spec)


def test_parse_distance_and_grade(tmp_path: Path):
    """Reader accepts TBC RoadXML 6.4 DistanceAndGrade (and GradeAndVerticalDistance) tags."""
    spec = _base_spec()
    spec["templates"] = {
        "records": {"T": [{"h": 3.5, "v": -0.07, "code": "EOR"}]},
        "positions": [
            {"station": 100.0, "left": "T", "right": "T"},
            {"station": 130.0, "left": "T", "right": "T"},
        ],
    }
    xml_text = build_rxl(spec).replace(
        "<DistanceAndVerticalDistance>\n"
        "      <Code>EOR</Code>\n"
        "      <ApplySuperelevation>false</ApplySuperelevation>\n"
        "      <ApplyWidening>false</ApplyWidening>\n"
        "      <HorizontalDistance>3.50000000</HorizontalDistance>\n"
        "      <VerticalDistance>-0.07000000</VerticalDistance>\n"
        "      <ApplyRollover>false</ApplyRollover>\n"
        "      <RolloverGrade />\n"
        "      <CreateGap>false</CreateGap>\n"
        "    </DistanceAndVerticalDistance>",
        "<DistanceAndGrade>\n"
        "      <Code>EOR</Code>\n"
        "      <ApplySuperelevation>false</ApplySuperelevation>\n"
        "      <ApplyWidening>false</ApplyWidening>\n"
        "      <HorizontalDistance>3.25</HorizontalDistance>\n"
        "      <Grade>2.00000000</Grade>\n"
        "      <ApplyRollover>false</ApplyRollover>\n"
        "      <RolloverGrade />\n"
        "      <CreateGap>false</CreateGap>\n"
        "    </DistanceAndGrade>\n"
        "    <GradeAndVerticalDistance>\n"
        "      <Code>SHLD</Code>\n"
        "      <Grade>-4.0</Grade>\n"
        "      <VerticalDistance>-0.04</VerticalDistance>\n"
        "    </GradeAndVerticalDistance>",
    )
    rxl_path = tmp_path / "dist_grade.rxl"
    rxl_path.write_text(xml_text, encoding="utf-8")

    cor = Corridor.load(rxl_path)
    rt = cor.side(100.0, "R")
    # 3.25 m at +2.0% -> v = +0.065 -> z = 100.065
    assert rt[0] == pytest.approx((3.25, 100.065), abs=1e-6)
    # -0.04 m at -4.0% -> h = 1.00 m -> offset = 4.25 m, z = 100.025
    assert rt[1] == pytest.approx((4.25, 100.025), abs=1e-6)
