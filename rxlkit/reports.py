"""Corridor key stations and Station/Offset/Elevation (SOE) reporting."""
from __future__ import annotations

import csv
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
