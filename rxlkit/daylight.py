"""Pure-NumPy corridor SideSlope daylighting against target, rock, and priority design TIN surfaces."""
from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET
from typing import Callable, Sequence

import numpy as np

from .landxml import Surface
from .roadxml import Alignment, Profile, Segment


class TinSampler:
    """Fast pure-NumPy elevation sampler for a LandXML ``Surface`` (points = North, East, Z).

    Pre-clips faces to an optional ``bbox = (nmin, nmax, emin, emax)``, drops zero-area faces,
    and evaluates ``sampler(north, east) -> float | np.ndarray`` (``np.nan`` outside coverage).
    """

    def __init__(self, surface: Surface, bbox: tuple[float, float, float, float] | None = None):
        pts = np.asarray(surface.points, dtype=float)
        faces = np.asarray(surface.faces, dtype=int)
        if len(faces) == 0:
            self._pts = np.zeros((0, 3), dtype=float)
            self._faces = np.zeros((0, 3), dtype=int)
            self._fn_min = self._fn_max = self._fe_min = self._fe_max = np.zeros(0, dtype=float)
            return

        if bbox is not None:
            nmin, nmax, emin, emax = bbox
            pf = pts[faces]
            overlap = (
                (pf[:, :, 0].max(axis=1) >= nmin)
                & (pf[:, :, 0].min(axis=1) <= nmax)
                & (pf[:, :, 1].max(axis=1) >= emin)
                & (pf[:, :, 1].min(axis=1) <= emax)
            )
            faces = faces[overlap]

        if len(faces) == 0:
            self._pts = np.zeros((0, 3), dtype=float)
            self._faces = np.zeros((0, 3), dtype=int)
            self._fn_min = self._fn_max = self._fe_min = self._fe_max = np.zeros(0, dtype=float)
            return

        a, b, c = pts[faces[:, 0]], pts[faces[:, 1]], pts[faces[:, 2]]
        d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        faces = faces[np.abs(d) > 1e-10]

        if len(faces) == 0:
            self._pts = np.zeros((0, 3), dtype=float)
            self._faces = np.zeros((0, 3), dtype=int)
            self._fn_min = self._fn_max = self._fe_min = self._fe_max = np.zeros(0, dtype=float)
            return

        used, inv = np.unique(faces.ravel(), return_inverse=True)
        self._pts = pts[used]
        self._faces = inv.reshape(-1, 3)
        p_f = self._pts[self._faces]
        self._fn_min = p_f[:, :, 0].min(axis=1)
        self._fn_max = p_f[:, :, 0].max(axis=1)
        self._fe_min = p_f[:, :, 1].min(axis=1)
        self._fe_max = p_f[:, :, 1].max(axis=1)

    def _eval_one(self, north: float, east: float) -> float:
        if len(self._faces) == 0:
            return float("nan")
        cand = (
            (north >= self._fn_min - 1e-9)
            & (north <= self._fn_max + 1e-9)
            & (east >= self._fe_min - 1e-9)
            & (east <= self._fe_max + 1e-9)
        )
        idx = np.where(cand)[0]
        if len(idx) == 0:
            return float("nan")
        F = self._faces[idx]
        A, B, C = self._pts[F[:, 0]], self._pts[F[:, 1]], self._pts[F[:, 2]]
        d = (B[:, 0] - A[:, 0]) * (C[:, 1] - A[:, 1]) - (B[:, 1] - A[:, 1]) * (C[:, 0] - A[:, 0])
        u = ((north - A[:, 0]) * (C[:, 1] - A[:, 1]) - (east - A[:, 1]) * (C[:, 0] - A[:, 0])) / d
        v = ((B[:, 0] - A[:, 0]) * (east - A[:, 1]) - (B[:, 1] - A[:, 1]) * (north - A[:, 0])) / d
        m = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9)
        if not np.any(m):
            return float("nan")
        k = int(np.argmax(m))
        return float(A[k, 2] + u[k] * (B[k, 2] - A[k, 2]) + v[k] * (C[k, 2] - A[k, 2]))

    def __call__(self, north, east):
        if np.ndim(north) == 0 and np.ndim(east) == 0:
            return self._eval_one(float(north), float(east))
        n_arr = np.asarray(north, dtype=float)
        e_arr = np.asarray(east, dtype=float)
        out = np.empty(n_arr.shape, dtype=float)
        for i in range(n_arr.size):
            out.flat[i] = self._eval_one(float(n_arr.flat[i]), float(e_arr.flat[i]))
        return out


def _as_sampler(surf_or_fn, bbox=None) -> Callable:
    if surf_or_fn is None:
        return lambda n, e: np.full(np.shape(n), np.nan, dtype=float) if np.ndim(n) else float("nan")
    if isinstance(surf_or_fn, Surface):
        return TinSampler(surf_or_fn, bbox=bbox)
    return surf_or_fn


def daylight_ray(
    alignment: Alignment,
    sta: float,
    side: str,
    off0: float,
    z0: float,
    v_per_h: float,
    sampler: Callable,
    *,
    max_h: float = 45.0,
    step: float = 0.25,
) -> tuple[float, float] | None:
    """March outward from ``(off0, z0)`` along slope ``v_per_h`` (dZ/dH) until crossing ``sampler``.

    ``off0`` is signed (negative = left, positive = right). ``side`` is ``'L'/'left'`` or ``'R'/'right'``.
    Returns ``(h_dist, z_hit)`` or ``None`` if no crossing occurs within ``max_h``.
    """
    sgn = -1.0 if side.strip().upper().startswith("L") else 1.0
    hs = np.arange(0.0, max_h + step * 0.5, step)
    offs = off0 + sgn * hs
    ne = np.array([alignment.point(sta, float(o)) for o in offs])
    zs = np.asarray(sampler(ne[:, 0], ne[:, 1]), dtype=float)
    zr = z0 + v_per_h * hs
    diff = zr - zs  # positive when ray is above surface

    valid = ~np.isnan(diff)
    if not np.any(valid):
        return None

    idx = np.where(valid)[0]
    for k in range(len(idx) - 1):
        i0, i1 = int(idx[k]), int(idx[k + 1])
        if i1 - i0 > 4:
            continue
        d0, d1 = float(diff[i0]), float(diff[i1])
        if (v_per_h > 0 and d0 <= 0.0 and d1 >= 0.0) or (v_per_h < 0 and d0 >= 0.0 and d1 <= 0.0):
            denom = d1 - d0
            frac = 0.0 if abs(denom) < 1e-12 else float(np.clip(-d0 / denom, 0.0, 1.0))
            h_hit = float(hs[i0] + frac * (hs[i1] - hs[i0]))
            z_hit = float(z0 + v_per_h * h_hit)
            return h_hit, z_hit
    return None


def daylight_section(
    alignment: Alignment,
    sta: float,
    side: str,
    hinge_off: float,
    hinge_z: float,
    target_surface,
    *,
    cut_ratio: float = 2.0,
    fill_ratio: float = 2.0,
    rock_surface=None,
    rock_cut_ratio: float = 0.125,
    rock_bench_width: float = 0.0,
    priority_surfaces: Sequence | None = None,
    priority_tie_dist: float = 2.5,
    priority_tie_dz: float = 0.60,
    force_cut: bool = False,
    max_h: float = 45.0,
    step: float = 0.25,
) -> tuple[list[Segment], str]:
    """Compute daylighting ``Segment`` list outward from ``(hinge_off, hinge_z)`` on ``side``.

    Slopes are given as positive horizontal-to-vertical ratios (H:1V), e.g. ``2.0`` for 2H:1V
    and ``0.125`` for 1H:8V rock cuts.

    If ``priority_surfaces`` are provided (e.g. an intersecting road or adjacent pad TIN),
    they override ``target_surface`` wherever they cover ``(N, E)`` and produce a flush
    ``CATCH_DESIGN`` tie when within ``priority_tie_dist`` and ``priority_tie_dz`` of the hinge.

    Returns ``(segments, status)``.
    """
    sgn = -1.0 if side.strip().upper().startswith("L") else 1.0
    og_s = _as_sampler(target_surface)
    rk_s = _as_sampler(rock_surface)
    prio_list = [_as_sampler(p) for p in (priority_surfaces or [])]

    def _prio_eval(n, e):
        if not prio_list:
            return np.full(np.shape(n), np.nan, dtype=float) if np.ndim(n) else float("nan")
        out = np.full(np.shape(n), np.nan, dtype=float) if np.ndim(n) else float("nan")
        for ps in prio_list:
            z = ps(n, e)
            if np.ndim(n):
                z_arr = np.asarray(z, dtype=float)
                out = np.where(np.isnan(out) & ~np.isnan(z_arr), z_arr, out)
            else:
                if math.isnan(out) and not math.isnan(float(z)):
                    out = float(z)
        return out

    def _eff_target(n, e):
        if not prio_list:
            return og_s(n, e)
        zp = _prio_eval(n, e)
        zo = og_s(n, e)
        if np.ndim(n):
            zp_a = np.asarray(zp, dtype=float)
            zo_a = np.asarray(zo, dtype=float)
            return np.where(~np.isnan(zp_a), zp_a, zo_a)
        return zp if not math.isnan(zp) else zo

    # 1. Flush priority design surface junction tie (when not forcing a ditch/cut backslope)
    if prio_list and not force_cut and priority_tie_dist > 0:
        hs_p = np.arange(0.0, priority_tie_dist + 0.05, 0.10)
        ne_p = np.array([alignment.point(sta, hinge_off + sgn * float(h)) for h in hs_p])
        zp = np.asarray(_prio_eval(ne_p[:, 0], ne_p[:, 1]), dtype=float)
        ok = ~np.isnan(zp)
        if np.any(ok):
            i0 = int(np.argmax(ok))
            if abs(float(zp[i0]) - hinge_z) <= priority_tie_dz:
                if hs_p[i0] <= 0.01:
                    return [], "AT_GRADE"
                return [Segment("CATCH_DESIGN", float(hs_p[i0]), float(zp[i0]) - hinge_z)], "AT_GRADE"

    n_h, e_h = alignment.point(sta, hinge_off)
    z_tgt_h = float(_eff_target(n_h, e_h))
    z_rk_h = float(rk_s(n_h, e_h)) if rock_surface is not None else float("nan")

    in_cut = (not math.isnan(z_tgt_h)) and (hinge_z < z_tgt_h - 0.02)
    in_rock = (
        (rock_surface is not None)
        and (not math.isnan(z_rk_h))
        and (hinge_z < z_rk_h - 0.02)
        and (math.isnan(z_tgt_h) or in_cut)
    )

    cut_v_per_h = 1.0 / float(cut_ratio)
    fill_v_per_h = -1.0 / float(fill_ratio)
    rock_v_per_h = 1.0 / float(rock_cut_ratio)

    if force_cut or in_rock or in_cut:
        segs: list[Segment] = []
        cur_off, cur_z = hinge_off, hinge_z

        if in_rock:
            rk_step = min(step, 0.10)
            rk_max = min(max_h, 15.0)
            rk_hit = daylight_ray(alignment, sta, side, cur_off, cur_z, rock_v_per_h, rk_s, max_h=rk_max, step=rk_step)
            tgt_hit_rk = daylight_ray(
                alignment, sta, side, cur_off, cur_z, rock_v_per_h, _eff_target, max_h=rk_max, step=rk_step
            )
            if tgt_hit_rk is not None and (rk_hit is None or tgt_hit_rk[0] <= rk_hit[0] + 0.02):
                h, z = tgt_hit_rk
                if h > 0.01:
                    segs.append(Segment("CATCH_ROCK", h, z - cur_z))
                return segs, "CUT_ROCK_ONLY"
            if rk_hit is not None:
                h, z = rk_hit
                if h > 0.01:
                    segs.append(Segment("TOR", h, z - cur_z))
                    cur_off = cur_off + sgn * h
                    cur_z = z
                n_t, e_t = alignment.point(sta, cur_off)
                z_tgt_t = float(_eff_target(n_t, e_t))
                if not math.isnan(z_tgt_t) and cur_z < z_tgt_t - 0.02:
                    if rock_bench_width > 0.0:
                        bh_steps = np.arange(0.20, rock_bench_width + 0.05, 0.20)
                        b_offs = cur_off + sgn * bh_steps
                        b_ne = np.array([alignment.point(sta, float(o)) for o in b_offs])
                        b_rk = np.asarray(rk_s(b_ne[:, 0], b_ne[:, 1]), dtype=float)
                        b_tg = np.asarray(_eff_target(b_ne[:, 0], b_ne[:, 1]), dtype=float)
                        bench_h, bench_z = 0.0, cur_z
                        for bh, zrk, ztg in zip(bh_steps, b_rk, b_tg):
                            if math.isnan(zrk):
                                break
                            if not math.isnan(ztg) and zrk >= ztg - 0.01:
                                segs.append(Segment("CATCH_ROCK", float(bh), float(ztg) - cur_z))
                                return segs, "CUT_ROCK_ONLY"
                            bench_h, bench_z = float(bh), float(zrk)
                        if bench_h > 0.01:
                            segs.append(Segment("ROCK_BENCH", bench_h, bench_z - cur_z))
                            cur_off = cur_off + sgn * bench_h
                            cur_z = bench_z
                    ob_hit = daylight_ray(
                        alignment, sta, side, cur_off, cur_z, cut_v_per_h, _eff_target, max_h=max_h, step=step
                    )
                    if ob_hit is not None:
                        h2, z2 = ob_hit
                        if h2 > 0.01:
                            segs.append(Segment("CATCH_CUT", h2, z2 - cur_z))
                        return segs, ("CUT_ROCK_BENCH_OB" if rock_bench_width > 0 else "CUT_ROCK_OB")
                    return segs, "CUT_ROCK_OB_NOCATCH"
                return segs, "CUT_ROCK_TOR"

        ob_hit = daylight_ray(alignment, sta, side, cur_off, cur_z, cut_v_per_h, _eff_target, max_h=max_h, step=step)
        if ob_hit is not None:
            h, z = ob_hit
            if h > 0.01:
                segs.append(Segment("CATCH_CUT", h, z - cur_z))
            return segs, "CUT_OB"
        if not math.isnan(z_tgt_h) and cur_z > z_tgt_h + 0.02:
            fl_hit = daylight_ray(alignment, sta, side, cur_off, cur_z, fill_v_per_h, _eff_target, max_h=max_h, step=step)
            if fl_hit is not None:
                h, z = fl_hit
                if h > 0.01:
                    segs.append(Segment("CATCH_FILL", h, z - cur_z))
                return segs, "FILL_FROM_DITCH"
        return segs, "CUT_NOCATCH"

    if not math.isnan(z_tgt_h):
        if abs(hinge_z - z_tgt_h) <= 0.02:
            return [], "AT_GRADE"
        fl_hit = daylight_ray(alignment, sta, side, hinge_off, hinge_z, fill_v_per_h, _eff_target, max_h=max_h, step=step)
        if fl_hit is not None:
            h, z = fl_hit
            if h > 0.01:
                return [Segment("CATCH_FILL", h, z - hinge_z)], "FILL"
            return [], "AT_GRADE"
        return [], "FILL_NOCATCH"

    return [], "NO_TARGET"


def resolve_daylight(
    spec: dict,
    target_surface,
    *,
    rock_surface=None,
    priority_surfaces: Sequence | None = None,
    step: float | None = None,
    cut_ratio: float = 2.0,
    fill_ratio: float = 2.0,
    rock_cut_ratio: float = 0.125,
    rock_bench_width: float = 0.0,
    max_h: float = 45.0,
    search_step: float = 0.25,
) -> dict:
    """Resolve template segments marked with ``"sideslope": True`` into daylighted per-station
    RoadXML templates against ``target_surface`` (and optional ``rock_surface`` / ``priority_surfaces``).

    Each ``"sideslope": True`` segment dict may override defaults with keys ``cut_ratio``,
    ``fill_ratio``, ``rock_cut_ratio``, ``rock_bench_width``, ``force_cut``, and ``max_h``.
    """
    from .builder import build_rxl

    skel = {
        "name": spec.get("name", "CORRIDOR"),
        "station_interval": spec.get("station_interval", 5.0),
        "horizontal": spec["horizontal"],
        "vertical": spec.get("vertical", {}),
    }
    root = ET.fromstring(build_rxl(skel))
    al = Alignment(root.find("HorizontalAlignment"))
    va = root.find("VerticalAlignment")
    prof = None if va is None else Profile(va)

    tpl = spec.get("templates", {})
    orig_records = tpl.get("records", {})
    orig_positions = tpl.get("positions", [])
    if not orig_positions:
        return copy.deepcopy(spec)

    pos_sorted = sorted(orig_positions, key=lambda p: float(p["station"]))
    step_m = float(step if step is not None else spec.get("station_interval", 2.0))

    # Build corridor bounding box (+max_h buffer) for fast TinSampler pre-clipping
    s_first, s_last = float(pos_sorted[0]["station"]), float(pos_sorted[-1]["station"])
    cl_pts = np.array([al.point(s, 0.0) for s in np.linspace(s_first, s_last, max(2, int((s_last - s_first) / 5.0) + 1))])
    pad = max_h + 20.0
    bbox = (
        float(cl_pts[:, 0].min() - pad),
        float(cl_pts[:, 0].max() + pad),
        float(cl_pts[:, 1].min() - pad),
        float(cl_pts[:, 1].max() + pad),
    )

    tgt_s = _as_sampler(target_surface, bbox=bbox)
    rk_s = _as_sampler(rock_surface, bbox=bbox) if rock_surface is not None else None
    prio_s = [_as_sampler(p, bbox=bbox) for p in (priority_surfaces or [])]

    sample_set = {round(float(p["station"]), 6) for p in pos_sorted}
    for p0, p1 in zip(pos_sorted, pos_sorted[1:]):
        s0, s1 = float(p0["station"]), float(p1["station"])
        if (p0.get("left") is None and p0.get("right") is None) or (p1.get("left") is None and p1.get("right") is None):
            continue
        s = math.ceil(s0 / step_m) * step_m
        while s < s1 - 1e-6:
            sample_set.add(round(s, 6))
            s += step_m

    orig_sta_set = {round(float(p["station"]), 6) for p in pos_sorted}
    stations = []
    for st in sorted(sample_set):
        if not stations or st in orig_sta_set or (st - stations[-1] >= 0.005):
            stations.append(st)

    def _active_tname(st, side_key):
        for p in pos_sorted:
            if abs(float(p["station"]) - st) < 1e-6:
                return p.get(side_key)
        for p0, p1 in zip(pos_sorted, pos_sorted[1:]):
            s0, s1 = float(p0["station"]), float(p1["station"])
            if s0 < st < s1:
                if p0.get(side_key) is None or p1.get(side_key) is None:
                    return None
                return p0.get(side_key)
        return None

    def _seg_dv(seg, dh):
        if "slope" in seg:
            return dh * (float(seg["slope"]) / 100.0)
        if "ratio" in seg:
            return dh / float(seg["ratio"])
        return float(seg.get("v", 0.0))

    new_records = {}
    new_positions = []

    for st in stations:
        zc = 0.0 if prof is None else float(prof.elevation(st))
        pos_entry = {"station": st, "left": None, "right": None}
        for side_key, side_lbl, sgn in (("left", "L", -1.0), ("right", "R", 1.0)):
            tname = _active_tname(st, side_key)
            if tname is None:
                continue
            base_segs = orig_records[tname]
            has_ss = any(seg.get("sideslope") for seg in base_segs)
            if not has_ss:
                new_records[tname] = copy.deepcopy(base_segs)
                pos_entry[side_key] = tname
                continue

            cur_off = 0.0
            cur_z = zc
            resolved_segs = []
            for seg in base_segs:
                if seg.get("sideslope"):
                    dl_segs, _ = daylight_section(
                        al,
                        st,
                        side_lbl,
                        sgn * cur_off,
                        cur_z,
                        tgt_s,
                        cut_ratio=float(seg.get("cut_ratio", cut_ratio)),
                        fill_ratio=float(seg.get("fill_ratio", fill_ratio)),
                        rock_surface=rk_s,
                        rock_cut_ratio=float(seg.get("rock_cut_ratio", rock_cut_ratio)),
                        rock_bench_width=float(seg.get("rock_bench_width", rock_bench_width)),
                        priority_surfaces=prio_s,
                        force_cut=bool(seg.get("force_cut", False)),
                        max_h=float(seg.get("max_h", max_h)),
                        step=search_step,
                    )
                    for ds in dl_segs:
                        resolved_segs.append({"h": ds.h, "v": ds.v, "code": ds.code})
                        cur_off += ds.h
                        cur_z += ds.v
                else:
                    s_out = copy.deepcopy(seg)
                    dh = float(s_out["h"])
                    dv = _seg_dv(s_out, dh)
                    cur_off += dh
                    cur_z += dv
                    resolved_segs.append(s_out)

            r_tname = f"{tname}_DL{int(round(st * 100)):06d}_{side_lbl}"
            new_records[r_tname] = resolved_segs
            pos_entry[side_key] = r_tname

        new_positions.append(pos_entry)

    out_spec = copy.deepcopy(spec)
    out_spec["templates"] = {"records": new_records, "positions": new_positions}
    return out_spec
