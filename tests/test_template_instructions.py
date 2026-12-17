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
