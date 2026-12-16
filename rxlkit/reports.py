"""Corridor key stations and Station/Offset/Elevation (SOE) reporting."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Iterable

from .stations import fmt_sta


def _hal_transition_label(prev_tag: str, next_tag: str, prev_k: float, next_k: float) -> str:
    pair = (prev_tag, next_tag)
    if pair == ("Straight", "Arc"):
        return "PC"
    if pair == ("Arc", "Straight"):
        return "PT"
    if pair == ("Straight", "EntrySpiral"):
        return "TS"
    if pair == ("EntrySpiral", "Arc"):
        return "SC"
    if pair == ("Arc", "ExitSpiral"):
        return "CS"
    if pair == ("ExitSpiral", "Straight"):
        return "ST"
    if pair == ("Arc", "Arc"):
        return "PCC" if (prev_k * next_k >= 0) else "PRC"
    if pair == ("Straight", "Straight"):
        return "PI"
    return f"{prev_tag}->{next_tag}"


def key_stations(
    corridor,
    *,
    step: float | None = None,
    include_hal: bool = True,
    include_val: bool = True,
    include_templates: bool = True,
    include_superelevation: bool = True,
    merge_tol: float = 1e-3,
) -> list[tuple[float, list[str]]]:
    """Return sorted ``[(station, [labels...]), ...]`` of important stations along ``corridor``.

    Includes HAL points (``POB``, ``PC``, ``PT``, ``TS``, ``SC``, ``CS``, ``ST``, ``PCC``/``PRC``, ``POE``),
    VAL points (``VPI``, ``BVC``, ``EVC``, ``HIGH``/``LOW`` sag-summit points), applied template
    stations (``TPL``), superelevation stations (``SE``), and optional regular ``step`` multiples (``EVEN``).
    Labels at stations within ``merge_tol`` metres are merged cleanly.
    """
    raw: list[tuple[float, str]] = []
    al = corridor.alignment
    s_lo, s_hi = al.start, al.end

    if include_hal and al.elements:
        els = al.elements
        raw.append((float(els[0]["s0"]), "POB"))
        for a, b in zip(els, els[1:]):
            lbl = _hal_transition_label(a["tag"], b["tag"], a["k1"], b["k0"])
            raw.append((float(b["s0"]), lbl))
        raw.append((float(els[-1]["s0"] + els[-1]["L"]), "POE"))

    if include_val and corridor.profile is not None:
        vpis = corridor.profile.vpis
        for i, (si, zi, lvc) in enumerate(vpis):
            if lvc > 0 and 0 < i < len(vpis) - 1:
                bvc = si - lvc / 2.0
                evc = si + lvc / 2.0
                raw.append((float(bvc), "BVC"))
                raw.append((float(si), "VPI"))
                raw.append((float(evc), "EVC"))
                g1 = (zi - vpis[i - 1][1]) / (si - vpis[i - 1][0])
                g2 = (vpis[i + 1][1] - zi) / (vpis[i + 1][0] - si)
                if g1 * g2 < 0:
                    dx = -g1 * lvc / (g2 - g1)
                    s_ext = bvc + dx
                    raw.append((float(s_ext), "HIGH" if g1 > 0 else "LOW"))
            else:
                raw.append((float(si), "VPI"))

    if include_templates and corridor.templates is not None:
        for st in corridor.templates.stations:
            raw.append((float(st), "TPL"))

    if include_superelevation and getattr(corridor, "superelevation", None):
        for rec in corridor.superelevation.records:
            raw.append((float(rec[0]), "SE"))

    if step is not None and step > 0:
        if corridor.templates is not None and corridor.templates.applied:
            e0, e1 = corridor.extent
        else:
            e0, e1 = s_lo, s_hi
        s = math.ceil(e0 / step) * step
        while s <= e1 + 1e-9:
            raw.append((round(float(s), 6), "EVEN"))
            s += step

    # Keep only stations within alignment bounds and merge within merge_tol
    raw = [(s, lbl) for s, lbl in raw if s_lo - 1e-6 <= s <= s_hi + 1e-6]
    raw.sort(key=lambda x: x[0])

    merged: list[tuple[float, list[str]]] = []
    for s, lbl in raw:
        if merged and abs(s - merged[-1][0]) <= merge_tol:
            if lbl not in merged[-1][1]:
                merged[-1][1].append(lbl)
        else:
            merged.append((s, [lbl]))
    return merged


def _cl_grade_pct(corridor, sta: float, dh: float = 0.05) -> float | None:
    if corridor.profile is None:
        return None
    s0 = max(corridor.profile.start, sta - dh)
    s1 = min(corridor.profile.end, sta + dh)
    if s1 - s0 < 1e-6:
        return None
    z0 = float(corridor.profile.elevation(s0))
    z1 = float(corridor.profile.elevation(s1))
    return (z1 - z0) / (s1 - s0) * 100.0


def soe_rows(
    corridor,
    *,
    step: float | None = 10.0,
    include_key: bool = True,
    sides: Iterable[str] = ("CL", "L", "R"),
    codes: Iterable[str] | None = None,
    sta_group: int = 1000,
    decimals: int = 2,
) -> list[dict]:
    """Build Station/Offset/Elevation (SOE) report rows for ``corridor``.

    Each row is a dict with keys: ``station``, ``station_fmt``, ``labels``, ``side``, ``code``,
    ``offset``, ``north``, ``east``, ``elevation``, ``grade_pct``.
    """
    side_set = {s.strip().upper() for s in sides}
    code_filter = None if codes is None else {c.strip().upper() for c in codes}

    if include_key:
        sta_list = key_stations(corridor, step=step)
    else:
        if step is None or step <= 0:
            raise ValueError("step must be positive when include_key=False")
        sta_list = key_stations(
            corridor,
            step=step,
            include_hal=False,
            include_val=False,
            include_templates=False,
            include_superelevation=False,
        )

    rows: list[dict] = []
    for sta, labels in sta_list:
        lbl_str = ",".join(labels)
        s_fmt = fmt_sta(sta, decimals, sta_group)
        if corridor.profile is None:
            continue
        if sta < corridor.profile.start - 1e-6 or sta > corridor.profile.end + 1e-6:
            continue
        zc = float(corridor.profile.elevation(sta))
        g_pct = _cl_grade_pct(corridor, sta)

        if "CL" in side_set and (code_filter is None or "CL" in code_filter):
            nc, ec = corridor.alignment.point(sta, 0.0)
            rows.append({
                "station": round(sta, 4),
                "station_fmt": s_fmt,
                "labels": lbl_str,
                "side": "CL",
                "code": "CL",
                "offset": 0.0,
                "north": round(float(nc), 4),
                "east": round(float(ec), 4),
                "elevation": round(zc, 4),
                "grade_pct": None if g_pct is None else round(g_pct, 3),
            })

        if "L" in side_set or "R" in side_set:
            try:
                L_segs, R_segs = corridor.templates.at(sta)
            except ValueError:
                continue
            for side_tag, segs in (("L", L_segs), ("R", R_segs)):
                if side_tag not in side_set or not segs:
                    continue
                pts = corridor.side(sta, side_tag)
                for seg, (off, z) in zip(segs, pts):
                    code = seg[0] or side_tag
                    if code_filter is not None and code.upper() not in code_filter:
                        continue
                    n, e = corridor.alignment.point(sta, off)
                    rows.append({
                        "station": round(sta, 4),
                        "station_fmt": s_fmt,
                        "labels": lbl_str,
                        "side": side_tag,
                        "code": code,
                        "offset": round(float(off), 4),
                        "north": round(float(n), 4),
                        "east": round(float(e), 4),
                        "elevation": round(float(z), 4),
                        "grade_pct": None if g_pct is None else round(g_pct, 3),
                    })
    return rows


def write_soe_csv(path, rows: list[dict]) -> None:
    """Write SOE report rows to CSV."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fields = ["station", "station_fmt", "labels", "side", "code", "offset", "north", "east", "elevation", "grade_pct"]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def corridor_definition(corridor, *, sta_group: int = 1000, decimals: int = 2) -> dict:
    """Build a complete structured Corridor Definition Report dict covering HAL geometry,
    VAL VPIs/vertical curves/K-factors/extrema, template schedule, and superelevation table."""
    al = corridor.alignment
    closures = {(tag, round(s0, 6)): math.hypot(dn, de) for tag, s0, dn, de in al.closure()}

    hal_rows = []
    for el in al.elements:
        s0 = float(el["s0"])
        L = float(el["L"])
        s1 = s0 + L
        n0, e0, az0 = al.at(s0)
        n1, e1, az1 = al.at(s1)
        k0, k1 = float(el["k0"]), float(el["k1"])
        k_max = k1 if abs(k1) >= abs(k0) else k0
        radius = None if abs(k_max) < 1e-12 else round(1.0 / abs(k_max), 4)
        direction = None if abs(k_max) < 1e-12 else ("Right" if k_max > 0 else "Left")
        a_param = None
        if el["tag"] in ("EntrySpiral", "ExitSpiral") and radius is not None:
            a_param = round(math.sqrt(radius * L), 4)
        hal_rows.append({
            "tag": el["tag"],
            "start_station": round(s0, 4),
            "end_station": round(s1, 4),
            "start_fmt": fmt_sta(s0, decimals, sta_group),
            "end_fmt": fmt_sta(s1, decimals, sta_group),
            "length": round(L, 4),
            "start_az_deg": round(math.degrees(az0) % 360.0, 4),
            "end_az_deg": round(math.degrees(az1) % 360.0, 4),
            "radius": radius,
            "direction": direction,
            "a_param": a_param,
            "start_n": round(float(n0), 4),
            "start_e": round(float(e0), 4),
            "end_n": round(float(n1), 4),
            "end_e": round(float(e1), 4),
            "closure_m": round(closures.get((el["tag"], round(s0, 6)), 0.0), 5),
        })

    val_rows = []
    if corridor.profile is not None:
        vpis = corridor.profile.vpis
        for i, (si, zi, lvc) in enumerate(vpis):
            g_in = None if i == 0 else (zi - vpis[i - 1][1]) / (si - vpis[i - 1][0]) * 100.0
            g_out = None if i == len(vpis) - 1 else (vpis[i + 1][1] - zi) / (vpis[i + 1][0] - si) * 100.0
            k_fac = None
            bvc = evc = ext_type = ext_sta = ext_z = None
            if lvc > 0 and g_in is not None and g_out is not None:
                bvc = round(si - lvc / 2.0, 4)
                evc = round(si + lvc / 2.0, 4)
                if abs(g_out - g_in) > 1e-12:
                    k_fac = round(lvc / abs(g_out - g_in), 4)
                if g_in * g_out < 0:
                    dx = -g_in * lvc / (g_out - g_in)
                    s_ex = (si - lvc / 2.0) + dx
                    ext_type = "HIGH" if g_in > 0 else "LOW"
                    ext_sta = round(s_ex, 4)
                    ext_z = round(float(corridor.profile.elevation(s_ex)), 4)
            val_rows.append({
                "station": round(float(si), 4),
                "station_fmt": fmt_sta(si, decimals, sta_group),
                "elevation": round(float(zi), 4),
                "grade_in_pct": None if g_in is None else round(g_in, 4),
                "grade_out_pct": None if g_out is None else round(g_out, 4),
                "vc_length": round(float(lvc), 4),
                "k_factor": k_fac,
                "bvc": bvc,
                "evc": evc,
                "extrema_type": ext_type,
                "extrema_sta": ext_sta,
                "extrema_elev": ext_z,
            })

    tpl_rows = []
    if corridor.templates is not None:
        for st, L, R in corridor.templates.positions:
            l_cnt = 0 if L is None else len(L)
            r_cnt = 0 if R is None else len(R)
            l_w = 0.0 if L is None else round(sum(abs(seg[1]) for seg in L), 4)
            r_w = 0.0 if R is None else round(sum(abs(seg[1]) for seg in R), 4)
            tpl_rows.append({
                "station": round(float(st), 4),
                "station_fmt": fmt_sta(st, decimals, sta_group),
                "left_segments": l_cnt,
                "right_segments": r_cnt,
                "left_width": l_w,
                "right_width": r_w,
            })

    se_rows = []
    if getattr(corridor, "superelevation", None):
        for st, ls, rs, lw, rw in corridor.superelevation.records:
            se_rows.append({
                "station": round(float(st), 4),
                "station_fmt": fmt_sta(st, decimals, sta_group),
                "left_slope_pct": ls,
                "right_slope_pct": rs,
                "left_widening": lw,
                "right_widening": rw,
            })

    cor_ext = None
    if corridor.templates is not None and corridor.templates.applied:
        e0, e1 = corridor.extent
        cor_ext = (round(float(e0), 4), round(float(e1), 4))

    return {
        "name": corridor.name or "CORRIDOR",
        "horizontal_extent": (round(float(al.start), 4), round(float(al.end), 4)),
        "vertical_extent": None if corridor.profile is None else (round(float(corridor.profile.start), 4), round(float(corridor.profile.end), 4)),
        "corridor_extent": cor_ext,
        "horizontal": hal_rows,
        "vertical": val_rows,
        "templates": tpl_rows,
        "superelevation": se_rows,
    }


def format_definition_text(defn: dict) -> str:
    """Render a ``corridor_definition`` dict as a clean Markdown/text engineering report."""
    lines = [
        f"# Corridor Definition Report: {defn['name']}",
        "",
        f"- **Horizontal Alignment:** {defn['horizontal_extent'][0]:.3f} to {defn['horizontal_extent'][1]:.3f} "
        f"(length {defn['horizontal_extent'][1] - defn['horizontal_extent'][0]:.3f} m)",
    ]
    if defn["vertical_extent"]:
        lines.append(f"- **Vertical Profile:** {defn['vertical_extent'][0]:.3f} to {defn['vertical_extent'][1]:.3f}")
    if defn["corridor_extent"]:
        lines.append(f"- **Template Extent:** {defn['corridor_extent'][0]:.3f} to {defn['corridor_extent'][1]:.3f}")

    lines += [
        "",
        "## Horizontal Alignment",
        "| Element | Start | End | Length (m) | Azimuth In | Azimuth Out | Radius (m) | Dir | Spiral A | Closure (m) |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---:|",
    ]
    for r in defn["horizontal"]:
        rad = "-" if r["radius"] is None else f"{r['radius']:.3f}"
        d = r["direction"] or "-"
        ap = "-" if r["a_param"] is None else f"{r['a_param']:.3f}"
        lines.append(
            f"| {r['tag']} | {r['start_fmt']} | {r['end_fmt']} | {r['length']:.3f} | "
            f"{r['start_az_deg']:.4f} | {r['end_az_deg']:.4f} | {rad} | {d} | {ap} | {r['closure_m']:.4f} |"
        )

    if defn["vertical"]:
        lines += [
            "",
            "## Vertical Alignment (VPIs & Curves)",
            "| Station | Elev (m) | Grade In (%) | Grade Out (%) | VC Len (m) | K | Extrema |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
        for r in defn["vertical"]:
            gi = "-" if r["grade_in_pct"] is None else f"{r['grade_in_pct']:+.3f}"
            go = "-" if r["grade_out_pct"] is None else f"{r['grade_out_pct']:+.3f}"
            kf = "-" if r["k_factor"] is None else f"{r['k_factor']:.2f}"
            ex = "-" if not r["extrema_type"] else f"{r['extrema_type']} @ {r['extrema_sta']:.2f} (EL {r['extrema_elev']:.3f})"
            lines.append(f"| {r['station_fmt']} | {r['elevation']:.3f} | {gi} | {go} | {r['vc_length']:.2f} | {kf} | {ex} |")

    if defn["templates"]:
        lines += [
            "",
            "## Template Schedule",
            "| Station | Left Segs | Left Width (m) | Right Segs | Right Width (m) |",
            "|---|---:|---:|---:|---:|",
        ]
        for r in defn["templates"]:
            lines.append(
                f"| {r['station_fmt']} | {r['left_segments']} | {r['left_width']:.3f} | "
                f"{r['right_segments']} | {r['right_width']:.3f} |"
            )

    if defn["superelevation"]:
        lines += [
            "",
            "## Superelevation & Widening",
            "| Station | Left Slope (%) | Right Slope (%) | Left Widening (m) | Right Widening (m) |",
            "|---|---:|---:|---:|---:|",
        ]
        for r in defn["superelevation"]:
            ls = "-" if r["left_slope_pct"] is None else f"{r['left_slope_pct']:+.2f}"
            rs = "-" if r["right_slope_pct"] is None else f"{r['right_slope_pct']:+.2f}"
            lines.append(f"| {r['station_fmt']} | {ls} | {rs} | {r['left_widening']:.3f} | {r['right_widening']:.3f} |")

    return "\n".join(lines) + "\n"


def write_definition_report(corridor, path, *, sta_group: int = 1000, decimals: int = 2) -> dict:
    """Write a Corridor Definition Report to ``.md``, ``.txt``, ``.json``, or ``.xlsx``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    defn = corridor_definition(corridor, sta_group=sta_group, decimals=decimals)
    ext = out_path.suffix.lower()

    if ext == ".json":
        out_path.write_text(json.dumps(defn, indent=2), encoding="utf-8")
    elif ext == ".xlsx":
        try:
            import openpyxl
        except ImportError as exc:
            raise ImportError("openpyxl is required to write .xlsx definition reports") from exc
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Summary"
        ws.append(["Field", "Value"])
        ws.append(["Corridor", defn["name"]])
        ws.append(["Horizontal Start", defn["horizontal_extent"][0]])
        ws.append(["Horizontal End", defn["horizontal_extent"][1]])
        ws.append(["Horizontal Length (m)", round(defn["horizontal_extent"][1] - defn["horizontal_extent"][0], 4)])
        if defn["vertical_extent"]:
            ws.append(["Vertical Start", defn["vertical_extent"][0]])
            ws.append(["Vertical End", defn["vertical_extent"][1]])
        if defn["corridor_extent"]:
            ws.append(["Corridor Start", defn["corridor_extent"][0]])
            ws.append(["Corridor End", defn["corridor_extent"][1]])

        def _add_sheet(title, rows):
            if not rows:
                return
            sh = wb.create_sheet(title)
            cols = list(rows[0].keys())
            sh.append(cols)
            for r in rows:
                sh.append([r[c] for c in cols])

        _add_sheet("Horizontal", defn["horizontal"])
        _add_sheet("Vertical", defn["vertical"])
        _add_sheet("Templates", defn["templates"])
        _add_sheet("Superelevation", defn["superelevation"])
        wb.save(out_path)
    else:
        out_path.write_text(format_definition_text(defn), encoding="utf-8")
    return defn
