"""Tests for corridor/wall breakline extraction, embedded LandXML surface linework, and optional DXF export."""
import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from rxlkit import (  # noqa: E402
    Corridor,
    PlanFeature,
    build_rxl,
    channel_surface,
    corridor_features,
    read_plan_features,
    read_surface,
    tin,
    wall_features,
    write_dxf_features,
    write_surfaces,
)
from rxlkit.cli import main  # noqa: E402

import synthetic  # noqa: E402

NS = "{http://www.landxml.org/schema/LandXML-1.2}"


class CorridorLineworkTest(unittest.TestCase):
    def test_corridor_features_handles_step_and_shared_codes(self):
        c = Corridor(ET.fromstring(synthetic.rxl_text()))
        feats = corridor_features(c, step=1.0)
        names = [f.name for f in feats]
        self.assertIn("CL", names)
        # INVERT and WALL exist on both L and R in synthetic -> disambiguated with L / R prefix
        self.assertIn("L INVERT", names)
        self.assertIn("R INVERT", names)
        self.assertIn("L WALL", names)
        self.assertIn("R WALL", names)
        # Entrance (0..9.99) has 1 segment, main run (10..100) has 2 -> split into 2 L INVERT pieces
        self.assertEqual(names.count("L INVERT"), 2)
        self.assertEqual(names.count("L WALL"), 1)
        for f in feats:
            self.assertGreaterEqual(len(f.points), 2)
            self.assertEqual(f.points.shape[1], 3)

    def test_unique_side_codes_and_code_transitions(self):
        # Road with unique left/right codes and a rock -> ditch code transition midway (local coords)
        spec = {
            "name": "ROAD TEST",
            "horizontal": {
                "start_station": 0.0,
                "pis": [{"north": 1000.0, "east": 2000.0}, {"north": 1100.0, "east": 2000.0}],
            },
            "vertical": {"vpis": [{"station": 0.0, "elevation": 100.0}, {"station": 100.0, "elevation": 98.0}]},
            "templates": {
                "records": {
                    "L1": [{"code": "LT EOP", "h": 2.0, "v": 0.04}],
                    "R_ROCK": [
                        {"code": "RT EOR", "h": 2.0, "v": -0.04},
                        {"code": "ROCK TIE", "h": 0.5, "v": 2.0},
                    ],
                    "R_DITCH": [
                        {"code": "RT EOR", "h": 2.0, "v": -0.04},
                        {"code": "DITCH TOP", "h": 1.2, "v": 0.8},
                    ],
                },
                "positions": [
                    {"station": 0.0, "left": "L1", "right": "R_ROCK"},
                    {"station": 50.0, "left": "L1", "right": "R_ROCK"},
                    {"station": 55.0, "left": "L1", "right": "R_DITCH"},
                    {"station": 100.0, "left": "L1", "right": "R_DITCH"},
                ],
            },
        }
        c = Corridor(ET.fromstring(build_rxl(spec)))
        feats = corridor_features(c, step=5.0)
        by_name = {f.name: f for f in feats}
        self.assertEqual(set(by_name), {"CL", "LT EOP", "RT EOR", "ROCK TIE", "DITCH TOP"})
        # Check exact crossfall on LT EOP (+0.04) and RT EOR (-0.04) at station 0 (EL 100.0)
        self.assertAlmostEqual(by_name["LT EOP"].points[0, 2], 100.04, places=5)
        self.assertAlmostEqual(by_name["RT EOR"].points[0, 2], 99.96, places=5)

    def test_write_surfaces_embeds_breaklines_and_plan_features(self):
        c = Corridor(ET.fromstring(synthetic.rxl_text()))
        s = channel_surface(c, step=1.0, name="TEST SURF")
        feats = corridor_features(c, step=1.0, layer="TEST LINEWORK")
        with tempfile.TemporaryDirectory() as d:
            xml = os.path.join(d, "surf.xml")
            write_surfaces(xml, [s], features=feats, project_name="TEST PROJ")
            # TIN still reads cleanly and passes quality checks
            s2 = read_surface(xml)
            self.assertEqual(s2.name, "TEST SURF")
            self.assertTrue(tin.quality_ok(tin.quality(s2.points, s2.faces)))
            # SourceData/Breaklines present inside Surface
            root = ET.parse(xml).getroot()
            brks = root.findall(f".//{NS}Surface/{NS}SourceData/{NS}Breaklines/{NS}Breakline")
            self.assertEqual(len(brks), len(feats))
            # Top-level PlanFeatures round-trip cleanly with exact coordinates
            pfs = read_plan_features(xml)
            self.assertEqual(len(pfs), len(feats))
            for orig, back in zip(feats, pfs):
                self.assertEqual(orig.name, back.name)
                self.assertEqual(orig.layer, back.layer)
                self.assertLess(np.abs(orig.points - back.points).max(), 1e-4)

    def test_channel_cli_defaults_no_linework_and_dxf(self):
        with tempfile.TemporaryDirectory() as d:
            rxl = os.path.join(d, "c.rxl")
            with open(rxl, "w", encoding="utf-8") as fh:
                fh.write(synthetic.rxl_text())

            # Default: embeds linework in LandXML, no DXF
            xml_default = os.path.join(d, "default.xml")
            self.assertEqual(main(["channel", rxl, xml_default, "--step", "1.0"]), 0)
            self.assertEqual(main(["check", xml_default]), 0)
            pfs = read_plan_features(xml_default)
            self.assertGreater(len(pfs), 0)
            self.assertFalse(os.path.exists(os.path.join(d, "default.dxf")))

            # --no-linework: bare TIN only
            xml_bare = os.path.join(d, "bare.xml")
            self.assertEqual(main(["channel", rxl, xml_bare, "--step", "1.0", "--no-linework"]), 0)
            self.assertEqual(read_plan_features(xml_bare), [])

            # --dxf (implicit sibling path) + --dxf custom path
            xml_dxf = os.path.join(d, "with_dxf.xml")
            self.assertEqual(main(["channel", rxl, xml_dxf, "--step", "1.0", "--dxf"]), 0)
            dxf_path = os.path.join(d, "with_dxf.dxf")
            self.assertTrue(os.path.exists(dxf_path))
            txt = open(dxf_path, encoding="ascii").read()
            self.assertIn("POLYLINE", txt)
            self.assertIn("VERTEX", txt)
            self.assertIn("EOF", txt)
            # If ezdxf is installed, verify strict DXF parse and coordinate match
            try:
                import ezdxf
            except ImportError:
                ezdxf = None
            if ezdxf is not None:
                doc = ezdxf.readfile(dxf_path)
                plines = list(doc.modelspace().query("POLYLINE"))
                self.assertEqual(len(plines), len(pfs))
                p0 = list(plines[0].vertices)[0].dxf.location
                # DXF (x=East, y=North, z=Z) vs PlanFeature (North, East, Z)
                self.assertAlmostEqual(p0.y, pfs[0].points[0, 0], places=4)
                self.assertAlmostEqual(p0.x, pfs[0].points[0, 1], places=4)
                self.assertAlmostEqual(p0.z, pfs[0].points[0, 2], places=4)

    def test_walls_cli_linework_and_dxf(self):
        with tempfile.TemporaryDirectory() as d:
            rxl = os.path.join(d, "c.rxl")
            with open(rxl, "w", encoding="utf-8") as fh:
                fh.write(synthetic.rxl_text())
            self.assertEqual(main(["walls", rxl, d, "--prefix", "W", "--step", "2.0", "--dxf"]), 0)
            for label in ("LEFT WALL", "RIGHT WALL"):
                xml = os.path.join(d, f"W - {label}.xml")
                dxf = os.path.join(d, f"W - {label}.dxf")
                self.assertEqual(main(["check", xml]), 0)
                self.assertEqual(len(read_plan_features(xml)), 2)  # TOE + TOP
                self.assertTrue(os.path.exists(dxf))

    def test_write_dxf_features_direct(self):
        f = PlanFeature(name="EDGE", points=np.array([[1000.0, 2000.0, 50.0], [1010.0, 2005.0, 51.0]]),
                        layer="TEST", color="0,255,255")
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "edge.dxf")
            write_dxf_features(p, [f])
            self.assertIn("TEST", open(p, encoding="ascii").read())


if __name__ == "__main__":
    unittest.main()
