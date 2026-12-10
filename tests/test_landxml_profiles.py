"""LandXML <Profile><ProfAlign> design profiles (made-up values, alignment at N 1000 / E 2000).

Curves are checked by their defining properties (tangent to both grades at BVC/EVC, smooth at the joint,
constant radius), not by re-running the same formulas.
"""
import math

import numpy as np
import pytest

from rxlkit import cli
from rxlkit.landxml import LandXMLProfile, read_alignment, read_profiles

PROFILE = """
      <Profile name="CL-TEST">
        <ProfSurf name="EG">
          <PntList2D>100 50 150 51 300 52</PntList2D>
        </ProfSurf>
        <ProfAlign name="FG">
          <PVI>100.0 100.000</PVI>
          <ParaCurve length="40.0">160.0 101.200</ParaCurve>
          <UnsymParaCurve lengthIn="10.0" lengthOut="30.0">220.0 100.000</UnsymParaCurve>
          <CircCurve length="20.0" radius="500.0">280.0 101.500</CircCurve>
          <PVI>320.0 101.000</PVI>
        </ProfAlign>
        <ProfAlign name="SUBGRADE">
          <PVI>100.0 99.400</PVI>
          <PVI>320.0 100.400</PVI>
        </ProfAlign>
      </Profile>"""


def _write(path, profile=PROFILE):
    path.write_text(f"""<?xml version="1.0" encoding="UTF-8"?>
<LandXML xmlns="http://www.landxml.org/schema/LandXML-1.2" version="1.2">
  <Alignments>
    <Alignment name="CL-TEST" staStart="100.0" length="220.0">
      <CoordGeom>
        <Line length="220.0"><Start>1000.0 2000.0</Start><End>1220.0 2000.0</End></Line>
      </CoordGeom>{profile}
    </Alignment>
  </Alignments>
</LandXML>
""", encoding="utf-8")
    return path


def _slope(p, s, h=1e-4):
    return (p.elevation(s + h) - p.elevation(s - h)) / (2 * h)


def test_alignment_gets_design_profiles(tmp_path):
    aln = read_alignment(_write(tmp_path / "a.xml"))
    assert [p.name for p in aln.profiles] == ["FG", "SUBGRADE"]  # ProfSurf (ground) skipped
    assert aln.profile.name == "FG"
    assert aln.profile.start == 100.0 and aln.profile.end == 320.0
    assert [p.name for p in read_profiles(tmp_path / "a.xml", "CL-TEST")] == ["FG", "SUBGRADE"]
    assert read_profiles(tmp_path / "a.xml", "OTHER") == []
    assert aln.profiles[1].elevation(210.0) == pytest.approx(99.9)
    g = aln.profile.grades()
    assert g[0] == (100.0, 100.0, None) and g[1][2] == pytest.approx(0.02)


def test_alignment_without_profile(tmp_path):
    aln = read_alignment(_write(tmp_path / "a.xml", profile=""))
    assert aln.profile is None and aln.profiles == []


def test_tangents_and_grades_outside_curves(tmp_path):
    p = read_alignment(_write(tmp_path / "a.xml")).profile
    # on tangents the profile is a straight line between PVIs
    assert p.elevation(120.0) == pytest.approx(100.4)
    assert p.elevation(195.0) == pytest.approx(101.2 - 0.02 * 35)
    assert p.elevation(250.0) == pytest.approx(100.0 + 0.025 * 30)
    assert p.elevation(320.0) == pytest.approx(101.0)
    with pytest.raises(ValueError):
        p.elevation(330.0)


def test_symmetric_parabola(tmp_path):
    p = read_alignment(_write(tmp_path / "a.xml")).profile
    g1, g2 = 0.02, -0.02
    for s, g in ((140.0, g1), (180.0, g2)):  # BVC / EVC: on the tangent and tangent to it
        assert p.elevation(s) == pytest.approx(101.2 + g * (s - 160.0), abs=1e-9)
        assert _slope(p, s + (1e-3 if s == 140.0 else -1e-3)) == pytest.approx(g, abs=1e-4)
    # middle ordinate L (g2 - g1) / 8 below the PVI
    assert p.elevation(160.0) == pytest.approx(101.2 + 40.0 * (g2 - g1) / 8)


def test_unsymmetric_parabola(tmp_path):
    p = read_alignment(_write(tmp_path / "a.xml")).profile
    g1, g2 = -0.02, 0.025
    assert p.elevation(210.0) == pytest.approx(100.0 - g1 * 10.0, abs=1e-9)  # BVC on the incoming tangent
    assert p.elevation(250.0) == pytest.approx(100.0 + g2 * 30.0, abs=1e-9)  # EVC on the outgoing tangent
    assert _slope(p, 210.001) == pytest.approx(g1, abs=1e-4)
    assert _slope(p, 249.999) == pytest.approx(g2, abs=1e-4)
    # smooth where the two parabolas meet (the PVI station), and sags above the PVI
    left = (p.elevation(220.0) - p.elevation(220.0 - 1e-4)) / 1e-4
    right = (p.elevation(220.0 + 1e-4) - p.elevation(220.0)) / 1e-4
    assert left == pytest.approx(right, abs=1e-4)
    assert p.elevation(220.0) > 100.0


def test_circular_curve(tmp_path):
    p = read_alignment(_write(tmp_path / "a.xml")).profile
    g1, g2 = 0.025, -0.0125
    R = 500.0
    t = R * math.tan(abs(math.atan(g2) - math.atan(g1)) / 2)
    bvc, evc = 280.0 - t * math.cos(math.atan(g1)), 280.0 + t * math.cos(math.atan(g2))
    assert p.elevation(bvc) == pytest.approx(101.5 + g1 * (bvc - 280.0), abs=1e-6)
    assert p.elevation(evc) == pytest.approx(101.5 + g2 * (evc - 280.0), abs=1e-6)
    assert _slope(p, bvc + 1e-3) == pytest.approx(g1, abs=1e-4)
    assert _slope(p, evc - 1e-3) == pytest.approx(g2, abs=1e-4)
    # constant radius: circle through three points on the curve
    xs = np.array([bvc + 1, 280.0, evc - 1])
    zs = p.elevation(xs)
    a, b, c = (np.hypot(*(np.array([xs[i], zs[i]]) - np.array([xs[j], zs[j]]))) for i, j in ((0, 1), (1, 2), (0, 2)))
    area = abs((xs[1] - xs[0]) * (zs[2] - zs[0]) - (xs[2] - xs[0]) * (zs[1] - zs[0])) / 2
    assert a * b * c / (4 * area) == pytest.approx(R, rel=1e-3)
    assert p.elevation(280.0) < 101.5  # crest below the PVI


def test_bad_profiles_rejected():
    with pytest.raises(ValueError):
        LandXMLProfile("x", [(0, 1, "PVI", 0, 0, 0), (0, 2, "PVI", 0, 0, 0)])
    with pytest.raises(ValueError):  # curve longer than the room between PVIs
        LandXMLProfile("x", [(0, 1, "PVI", 0, 0, 0), (10, 2, "Para", 20, 20, 0), (20, 1, "PVI", 0, 0, 0)])


def test_cli_points_and_info_with_landxml(tmp_path, capsys):
    xml = _write(tmp_path / "a.xml")
    csv = tmp_path / "pts.csv"
    csv.write_text("P,N,E,Z\n1,1020.0,2001.5,100.45\n2,1300.0,2000.0,\n", encoding="utf-8")
    assert cli.main(["points", str(xml), str(csv)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[1].split() == ["1", "120.000", "+1.500", "100.450", "100.400", "+0.050"]
    assert out[2].split()[:2] == ["2", "320.000"]
    assert cli.main(["info", str(xml)]) == 0
    info = capsys.readouterr().out
    assert "alignment: CL-TEST" in info and "VPIs (FG):" in info and "SUBGRADE" in info
