"""Synthetic tests for Phase 3.1: key_stations API and unified SOE report."""
import csv
import json
from pathlib import Path
import pytest

from rxlkit import (
    Corridor,
    batter_conformance,
    cli,
    corridor_definition,
    format_definition_text,
    key_stations,
    soe_rows,
    write_batter_csv,
    write_definition_report,
    write_rxl,
    write_soe_csv,
)


def _full_corridor_spec():
    """Corridor with clothoid spirals, a crest vertical curve (with summit HIGH point),
    templates, and superelevation."""
    return {
        "name": "SOE_ROAD",
        "station_interval": 10.0,
        "horizontal": {
            "start_station": 100.0,
            "pis": [
                {"north": 1000.0, "east": 2000.0},
                {"north": 1100.0, "east": 2000.0, "radius": 50.0, "spiral": 20.0},
                {"north": 1100.0, "east": 2100.0},
            ],
        },
        "vertical": {
            "vpis": [
                {"station": 100.0, "elevation": 100.0},
                {"station": 180.0, "elevation": 103.2, "length": 40.0},  # +4% in, -4% out -> summit at 180.0
                {"station": 260.0, "elevation": 100.0},
            ],
        },
        "templates": {
            "records": {
                "STD": [
                    {"h": 3.5, "slope": -2.0, "code": "EOP", "apply_superelevation": True},
                    {"h": 1.5, "slope": -4.0, "code": "SHLD"},
                ],
            },
            "positions": [
                {"station": 100.0, "both": "STD"},
                {"station": 250.0, "both": "STD"},
            ],
        },
        "superelevation": [
            {"station": 100.0, "left_slope": -2.0, "right_slope": -2.0},
            {"station": 150.0, "left_slope": 4.0,  "right_slope": -4.0},
            {"station": 250.0, "left_slope": -2.0, "right_slope": -2.0},
        ],
    }


def test_key_stations_hal_val_tpl_se_and_even(tmp_path: Path):
    rxl_path = tmp_path / "full.rxl"
    write_rxl(rxl_path, _full_corridor_spec())
    cor = Corridor.load(rxl_path)

    ks = cor.key_stations(step=50.0)
    all_labels = {lbl for _, lbls in ks for lbl in lbls}
    for expected in ("POB", "TS", "SC", "CS", "ST", "POE", "BVC", "VPI", "HIGH", "EVC", "TPL", "SE", "EVEN"):
        assert expected in all_labels, f"missing key station label {expected}"

    # Verify summit HIGH is at station 180.0 (symmetric +4% / -4% crest curve)
    high_stas = [s for s, lbls in ks if "HIGH" in lbls]
    assert len(high_stas) == 1
    assert high_stas[0] == pytest.approx(180.0, abs=1e-3)

    # Verify standalone key_stations matches Corridor.key_stations
    assert ks == key_stations(cor, step=50.0)


def test_soe_rows_and_csv_and_cli(tmp_path: Path, capsys):
    rxl_path = tmp_path / "full.rxl"
    write_rxl(rxl_path, _full_corridor_spec())
    cor = Corridor.load(rxl_path)

    rows = soe_rows(cor, step=50.0, include_key=True, sides=("CL", "L", "R"), codes=("CL", "EOP"))
    assert len(rows) > 0
    assert {r["code"] for r in rows} == {"CL", "EOP"}

    # Check Sta 100.0 CL & Right EOP (northbound: +East is right)
    r_100_cl = [r for r in rows if abs(r["station"] - 100.0) < 1e-3 and r["side"] == "CL"][0]
    r_100_rt = [r for r in rows if abs(r["station"] - 100.0) < 1e-3 and r["side"] == "R" and r["code"] == "EOP"][0]
    assert r_100_cl["station_fmt"] == "0+100.00"
    assert r_100_cl["elevation"] == pytest.approx(100.0, abs=1e-4)
    assert r_100_cl["grade_pct"] == pytest.approx(4.0, abs=0.05)
    assert r_100_rt["offset"] == pytest.approx(3.5, abs=1e-4)
    assert r_100_rt["east"] == pytest.approx(2003.5, abs=1e-3)
    assert r_100_rt["elevation"] == pytest.approx(99.93, abs=1e-4)

    # CSV round-trip
    out_csv = tmp_path / "soe.csv"
    write_soe_csv(out_csv, rows)
    with open(out_csv, "r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == len(rows)

    # CLI -o CSV + --key-only --cl-only
    cli_csv = tmp_path / "soe_cli.csv"
    rc = cli.main(["soe", str(rxl_path), "-o", str(cli_csv), "--key-only", "--cl-only"])
    assert rc == 0
    assert cli_csv.exists()
    with open(cli_csv, "r", encoding="utf-8", newline="") as fh:
        cli_rows = list(csv.DictReader(fh))
    assert all(r["side"] == "CL" for r in cli_rows)
    assert any("HIGH" in r["labels"] for r in cli_rows)

    # CLI stdout print
    rc2 = cli.main(["soe", str(rxl_path), "--key-only", "--codes", "CL"])
    assert rc2 == 0
    captured = capsys.readouterr().out
    assert "0+100.00" in captured
    assert "HIGH" in captured


def test_corridor_definition_report_md_json_xlsx_and_cli(tmp_path: Path):
    rxl_path = tmp_path / "full.rxl"
    write_rxl(rxl_path, _full_corridor_spec())
    cor = Corridor.load(rxl_path)

    defn = corridor_definition(cor)
    assert defn["name"] == "SOE_ROAD"
    assert [r["tag"] for r in defn["horizontal"]] == ["Straight", "EntrySpiral", "Arc", "ExitSpiral", "Straight"]
    assert defn["horizontal"][1]["a_param"] == pytest.approx((50.0 * 20.0) ** 0.5, abs=1e-3)
    assert defn["vertical"][1]["k_factor"] == pytest.approx(40.0 / 8.0, abs=1e-3)
    assert defn["vertical"][1]["extrema_type"] == "HIGH"
    assert len(defn["superelevation"]) == 3

    md_text = format_definition_text(defn)
    assert "# Corridor Definition Report: SOE_ROAD" in md_text
    assert "EntrySpiral" in md_text
    assert "HIGH @ 180.00" in md_text

    # Write .md, .json, and .xlsx via write_definition_report + CLI
    md_path = tmp_path / "defn.md"
    json_path = tmp_path / "defn.json"
    xlsx_path = tmp_path / "defn.xlsx"
    write_definition_report(cor, md_path)
    write_definition_report(cor, json_path)
    assert md_path.exists()
    assert json.loads(json_path.read_text(encoding="utf-8"))["name"] == "SOE_ROAD"

    rc = cli.main(["info", str(rxl_path), "--report", str(xlsx_path)])
    assert rc == 0
    assert xlsx_path.exists()
    import openpyxl
    wb = openpyxl.load_workbook(xlsx_path)
    assert set(wb.sheetnames) == {"Summary", "Horizontal", "Vertical", "Templates", "Superelevation"}


def test_batter_conformance_height_dependent_tol_and_cli(tmp_path: Path):
    """Eastbound cut batter on Left (+North): flat bench 0..5 m at EL 100, then 1H:1V batter
    rising from (off=-5, EL=100) to (off=-15, EL=110)."""
    spec = {
        "name": "BATTER_RD",
        "station_interval": 10.0,
        "horizontal": {
            "start_station": 100.0,
            "pis": [{"north": 1000.0, "east": 2000.0}, {"north": 1000.0, "east": 2040.0}],
        },
        "vertical": {
            "vpis": [{"station": 100.0, "elevation": 100.0}, {"station": 140.0, "elevation": 100.0}],
        },
        "templates": {
            "records": {
                "CUT": [
                    {"h": 5.0, "v": 0.0, "code": "TOE"},
                    {"h": 10.0, "v": 10.0, "code": "TOP"},
                ],
            },
            "positions": [{"station": 100.0, "both": "CUT"}, {"station": 140.0, "both": "CUT"}],
        },
    }
    rxl_path = tmp_path / "batter.rxl"
    write_rxl(rxl_path, spec)
    cor = Corridor.load(rxl_path)

    # On 1H:1V slope, normal is (-1/sqrt2, +1/sqrt2) in (abs_off, z).
    # Point 1: height 2 m -> tol = 0.05 + 0.02*2 = 0.09 m; exact on slope (off=-7, z=102) -> PASS
    # Point 2: height 8 m -> tol = 0.05 + 0.02*8 = 0.21 m; 0.15 m perp error -> PASS (passes only because height-dependent!)
    # Point 3: height 2 m -> tol = 0.09 m; 0.15 m perp error -> FAIL!
    s2 = 2.0 ** 0.5
    pts = [
        ("PT1", 1007.0, 2020.0, 102.0),
        ("PT2", 1013.0 - 0.15 / s2, 2020.0, 108.0 + 0.15 / s2),
        ("PT3", 1007.0 - 0.15 / s2, 2020.0, 102.0 + 0.15 / s2),
    ]
    res = batter_conformance(cor, pts, side="L", base_tol=0.05, height_rate=0.02, max_tol=0.30, ref_mode="toe")
    s = res["summary"]
    assert s["total"] == 3
    assert s["passed"] == 2
    assert s["failed"] == 1
    by_id = {r["point_id"]: r for r in res["rows"]}
    assert by_id["PT1"]["status"] == "PASS"
    assert by_id["PT2"]["status"] == "PASS"
    assert by_id["PT2"]["perp_delta"] == pytest.approx(0.15, abs=1e-3)
    assert by_id["PT3"]["status"] == "FAIL"

    # CLI test
    pts_csv = tmp_path / "pts.csv"
    pts_csv.write_text(
        "ID,N,E,Z\n" + "\n".join(f"{p[0]},{p[1]:.4f},{p[2]:.4f},{p[3]:.4f}" for p in pts) + "\n",
        encoding="utf-8",
    )
    out_csv = tmp_path / "batter_out.csv"
    rc = cli.main(["batter", str(rxl_path), str(pts_csv), "--side", "L", "-o", str(out_csv)])
    assert rc == 1  # non-zero exit code because 1 point failed
    assert out_csv.exists()
