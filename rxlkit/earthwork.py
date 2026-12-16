"""Curve-adjusted corridor earthwork (AEA with Pappus centroid correction) and multi-strata cut volumes."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from .daylight import TinSampler, _as_sampler
from .stations import fmt_sta


def _curvature_at(alignment, sta: float) -> float:
    """Signed horizontal curvature (1/R, + = right turn) at ``sta``."""
    T = alignment.table
    i = int(np.clip(np.searchsorted(T[:, 0], sta, side="right") - 1, 0, len(T) - 1))
    return float(T[i, 4])


def _area_and_centroid(offs: np.ndarray, depths: np.ndarray) -> tuple[float, float]:
    """Trapezoidal cross-section area and offset centroid of non-negative ``depths`` over ``offs``."""
    area = float(np.trapezoid(depths, offs))
    if area <= 1e-12:
        return 0.0, 0.0
    moment = float(np.trapezoid(depths * offs, offs))
    return area, moment / area


def corridor_earthwork(
    corridor,
    ground_surface,
    *,
    step: float = 2.0,
    offset_step: float = 0.25,
    strata: Sequence[tuple[str, object]] | None = None,
    top_stratum_name: str = "OVERBURDEN",
    cut_factor: float = 1.0,
    fill_factor: float = 1.0,
    curve_adjust: bool = True,
    start_station: float | None = None,
    end_station: float | None = None,
    sta_group: int = 1000,
    decimals: int = 2,
) -> dict:
    """Compute corridor cut/fill volumes by Average End Area with optional Pappus curve adjustment
    and multi-horizon geological strata breakdown.

    - ``ground_surface``: ``Surface`` or callable ``f(north, east) -> z``.
    - ``strata``: optional ordered sequence of ``(name, surface_or_fn)`` below ``ground_surface``
      (e.g. ``[("ROCK", rock_tin)]``). Cut between ``ground_surface`` and the first stratum is
      credited to ``top_stratum_name`` (default ``"OVERBURDEN"``); cut below each stratum horizon
      is credited to that stratum (ordered top-to-bottom).
    - ``curve_adjust=True`` applies Pappus's centroid theorem ``ds_eff = ds * (1 - kappa * x_bar)``
      so curved alignments (arcs & spirals) match exact 3D swept volumes.
    - ``cut_factor`` / ``fill_factor`` apply bulkage/shrinkage multipliers to adjusted totals.
    """
    e0, e1 = corridor.extent
    s_lo = e0 if start_station is None else max(e0, float(start_station))
    s_hi = e1 if end_station is None else min(e1, float(end_station))
    if s_hi <= s_lo:
        raise ValueError(f"empty station range {s_lo}..{s_hi}")

    # Build corridor bounding box for fast TinSampler pre-clipping
    al = corridor.alignment
    cl_pts = np.array([al.point(s, 0.0) for s in np.linspace(s_lo, s_hi, max(2, int((s_hi - s_lo) / 5.0) + 1))])
    pad = 80.0
    bbox = (
        float(cl_pts[:, 0].min() - pad),
        float(cl_pts[:, 0].max() + pad),
        float(cl_pts[:, 1].min() - pad),
        float(cl_pts[:, 1].max() + pad),
    )

    og_s = _as_sampler(ground_surface, bbox=bbox)
    strata_list = [(str(name), _as_sampler(surf, bbox=bbox)) for name, surf in (strata or [])]
    stratum_names = ([top_stratum_name] + [n for n, _ in strata_list]) if strata_list else []

    # Sample stations at regular `step` + template stations within [s_lo, s_hi]
    raw_stas = list(np.arange(s_lo, s_hi + 1e-9, step))
    if not raw_stas or abs(raw_stas[-1] - s_hi) > 1e-4:
        raw_stas.append(s_hi)
    for st in corridor.templates.stations:
        if s_lo - 1e-6 <= st <= s_hi + 1e-6:
            raw_stas.append(float(st))
    ordered = sorted({round(float(x), 6) for x in raw_stas})
    stations: list[float] = []
    for st in ordered:
        if not stations or st - stations[-1] >= 0.005:
            stations.append(st)
    if ordered and stations[-1] != ordered[-1]:
        stations[-1] = ordered[-1]

    # Per-station cross-section integration
    sec_data = []
    for st in stations:
        col = corridor.column(st)
        if len(col) < 2:
            continue
        col_o = np.array([p[0] for p in col], dtype=float)
        col_z = np.array([p[1] for p in col], dtype=float)
        o_min, o_max = float(col_o[0]), float(col_o[-1])
        if o_max - o_min < 1e-6:
            continue

        n_pts = max(2, int(math.ceil((o_max - o_min) / offset_step)) + 1)
        grid_o = np.unique(np.concatenate([np.linspace(o_min, o_max, n_pts), col_o]))
        z_des = np.interp(grid_o, col_o, col_z)
        ne = np.array([al.point(st, float(o)) for o in grid_o])
        z_og = np.asarray(og_s(ne[:, 0], ne[:, 1]), dtype=float)

        valid = ~np.isnan(z_og)
        if not np.any(valid):
            cut_a, cut_c, fill_a, fill_c = 0.0, 0.0, 0.0, 0.0
            s_areas = {n: 0.0 for n in stratum_names}
            s_cents = {n: 0.0 for n in stratum_names}
        else:
            dz = np.where(valid, z_og - z_des, 0.0)
            cut_d = np.maximum(dz, 0.0)
            fill_d = np.maximum(-dz, 0.0)
            cut_a, cut_c = _area_and_centroid(grid_o, cut_d)
            fill_a, fill_c = _area_and_centroid(grid_o, fill_d)

            s_areas = {}
            s_cents = {}
            if strata_list:
                # Ordered horizons from top (z_og) down through each stratum to z_des
                horizons = [np.where(valid, z_og, z_des)]
                for _, sf in strata_list:
                    zh = np.asarray(sf(ne[:, 0], ne[:, 1]), dtype=float)
                    # Where a stratum surface is NaN, treat as below design (no cut in that stratum)
                    zh_clean = np.where(np.isnan(zh), z_des, zh)
                    # Clamp monotonically <= previous horizon and >= z_des
                    zh_clamped = np.minimum(horizons[-1], np.maximum(zh_clean, z_des))
                    horizons.append(zh_clamped)
                horizons.append(z_des)
                for idx_s, sname in enumerate(stratum_names):
                    thick = np.where(valid, np.maximum(horizons[idx_s] - horizons[idx_s + 1], 0.0), 0.0)
                    sa, sc = _area_and_centroid(grid_o, thick)
                    s_areas[sname] = sa
                    s_cents[sname] = sc

        sec_data.append({
            "station": st,
            "kappa": _curvature_at(al, st),
            "cut_area": cut_a,
            "cut_centroid": cut_c,
            "fill_area": fill_a,
            "fill_centroid": fill_c,
            "strata_areas": s_areas,
            "strata_centroids": s_cents,
        })

    # Average End Area integration with optional Pappus centroid curve adjustment
    rows = []
    cut_cum = 0.0
    fill_cum = 0.0
    strata_cum = {n: 0.0 for n in stratum_names}

    for i, cur in enumerate(sec_data):
        if i == 0:
            cut_v = fill_v = 0.0
            s_vols = {n: 0.0 for n in stratum_names}
        else:
            prev = sec_data[i - 1]
            ds = cur["station"] - prev["station"]
            k_avg = 0.5 * (prev["kappa"] + cur["kappa"]) if curve_adjust else 0.0

            def _aea(a0, c0, a1, c1):
                if a0 + a1 <= 1e-12:
                    return 0.0
                c_bar = (a0 * c0 + a1 * c1) / (a0 + a1)
                factor = max(0.0, 1.0 - k_avg * c_bar)
                return 0.5 * (a0 + a1) * ds * factor

            cut_v = _aea(prev["cut_area"], prev["cut_centroid"], cur["cut_area"], cur["cut_centroid"])
            fill_v = _aea(prev["fill_area"], prev["fill_centroid"], cur["fill_area"], cur["fill_centroid"])
            s_vols = {}
            for sname in stratum_names:
                sv = _aea(
                    prev["strata_areas"][sname], prev["strata_centroids"][sname],
                    cur["strata_areas"][sname], cur["strata_centroids"][sname],
                )
                s_vols[sname] = sv
                strata_cum[sname] += sv

        cut_cum += cut_v
        fill_cum += fill_v
        row = {
            "station": round(cur["station"], 4),
            "station_fmt": fmt_sta(cur["station"], decimals, sta_group),
            "cut_area": round(cur["cut_area"], 4),
            "fill_area": round(cur["fill_area"], 4),
            "cut_vol": round(cut_v, 4),
            "fill_vol": round(fill_v, 4),
            "cut_cum": round(cut_cum, 4),
            "fill_cum": round(fill_cum, 4),
            "net_cum": round(cut_cum * cut_factor - fill_cum * fill_factor, 4),
        }
        if stratum_names:
            row["strata_areas"] = {n: round(cur["strata_areas"][n], 4) for n in stratum_names}
            row["strata_vols"] = {n: round(s_vols[n], 4) for n in stratum_names}
        rows.append(row)

    totals = {
        "cut_vol": round(cut_cum, 4),
        "fill_vol": round(fill_cum, 4),
        "cut_adj": round(cut_cum * cut_factor, 4),
        "fill_adj": round(fill_cum * fill_factor, 4),
        "net_vol": round(cut_cum * cut_factor - fill_cum * fill_factor, 4),
        "cut_factor": float(cut_factor),
        "fill_factor": float(fill_factor),
        "curve_adjusted": bool(curve_adjust),
        "strata_vols": {n: round(strata_cum[n], 4) for n in stratum_names},
    }
    return {"corridor": corridor.name, "stations": rows, "totals": totals}


def write_earthwork_csv(path, result: dict) -> None:
    """Write ``corridor_earthwork`` station table to CSV."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    stratum_names = list(result["totals"].get("strata_vols", {}).keys())
    fields = ["station", "station_fmt", "cut_area", "fill_area", "cut_vol", "fill_vol", "cut_cum", "fill_cum", "net_cum"]
    for n in stratum_names:
        fields.append(f"cut_vol_{n}")
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for r in result["stations"]:
            out_r = {k: r[k] for k in fields[:9]}
            for n in stratum_names:
                out_r[f"cut_vol_{n}"] = r["strata_vols"][n]
            w.writerow(out_r)
