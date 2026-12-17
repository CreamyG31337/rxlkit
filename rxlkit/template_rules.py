"""Corridor template pre-processors for Surface draping and Conditional instructions.

Both pre-processors expand high-level TBC-style template instructions into standard
per-station RoadXML segments (``DistanceAndVerticalDistance`` / ``CrossSlopeAndOffset`` /
etc.) before ``build_rxl`` emits XML, keeping full compatibility with TBC and Trimble Access.
"""
from __future__ import annotations

import copy
import math
import xml.etree.ElementTree as ET

import numpy as np

from .daylight import TinSampler


def _build_skeleton(spec):
    """Build horizontal + vertical alignment objects from a corridor spec."""
    from .builder import build_rxl
    from .roadxml import Alignment, Profile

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
    return al, prof


def _active_stations(orig_positions, step_m):
    """Return sorted sample stations covering all active spans between template positions."""
    pos_sorted = sorted(orig_positions, key=lambda p: float(p["station"]))
    sample_set = {round(float(p["station"]), 6) for p in pos_sorted}
    for p0, p1 in zip(pos_sorted, pos_sorted[1:]):
        s0, s1 = float(p0["station"]), float(p1["station"])
        if (p0.get("left") is None and p0.get("right") is None) or (
            p1.get("left") is None and p1.get("right") is None
        ):
            continue
        s = math.ceil(s0 / step_m) * step_m
        while s < s1 - 1e-6:
            sample_set.add(round(s, 6))
            s += step_m
    return sorted(sample_set)


def _active_template_at(pos_sorted, sta, side_key):
    """Return the active template name at ``sta`` on ``side_key`` ('left' or 'right')."""
    active = None
    for p in pos_sorted:
        if float(p["station"]) <= sta + 1e-6:
            active = p.get(side_key)
        else:
            break
    return active


def _make_samplers(surfaces):
    """Wrap a dict of ``name -> Surface | TinSampler`` into ``name -> TinSampler``."""
    out = {}
    if not surfaces:
        return out
    for name, obj in surfaces.items():
        out[name] = obj if isinstance(obj, TinSampler) else TinSampler(obj)
    return out


def _advance_node(seg, tname, h_cur, z_cur):
    """Advance ``(h_cur, z_cur)`` past a standard segment dict."""
    from .builder import _seg_dh_dv

    if "elev" in seg or "elevation" in seg:
        target_z = float(seg["elev"] if "elev" in seg else seg["elevation"])
        dv = target_z - z_cur
        if "h" in seg:
            dh = float(seg["h"])
        elif "slope" in seg or "ratio" in seg:
            from .builder import _seg_slope_pct

            sp = _seg_slope_pct(seg, tname)
            dh = 0.0 if abs(sp) < 1e-12 else abs(dv / (sp / 100.0))
        else:
            dh = 0.0
        return h_cur + dh, target_z
    if seg.get("slope_slope") or seg.get("sideslope") or seg.get("conditional") or "surface" in seg:
        return h_cur, z_cur
    dh, dv = _seg_dh_dv(seg, tname)
    return h_cur + dh, z_cur + dv


def _eval_condition(seg, sta, side_sign, h_cur, z_cur, al, samplers, tname):
    """Evaluate a conditional instruction dict at ``(sta, side_sign * h_cur, z_cur)``."""
    when = str(seg.get("when", "")).strip().lower()
    if not when:
        raise ValueError(f"conditional segment in {tname} missing 'when' condition")

    if when == "station_ge":
        return sta >= float(seg["threshold"]) - 1e-9
    if when == "station_le":
        return sta <= float(seg["threshold"]) + 1e-9
    if when == "station_between":
        lo, hi = seg["threshold"]
        return float(lo) - 1e-9 <= sta <= float(hi) + 1e-9

    # Surface-based conditions
    surf_name = seg.get("surface")
    if surf_name is None:
        if "ground" in samplers:
            surf_name = "ground"
        elif len(samplers) == 1:
            surf_name = next(iter(samplers))
        else:
            raise ValueError(
                f"conditional '{when}' in {tname} requires 'surface' name (available: {list(samplers)})"
            )
    if surf_name not in samplers:
        raise ValueError(f"conditional in {tname} references unknown surface '{surf_name}'")

    n_pt, e_pt = al.point(sta, side_sign * h_cur)
    z_gnd = float(samplers[surf_name](float(n_pt), float(e_pt)))
    if not np.isfinite(z_gnd):
        return False

    cut_depth = z_gnd - z_cur
    fill_depth = z_cur - z_gnd

    if when == "cut":
        return cut_depth > 1e-9
    if when == "fill":
        return fill_depth > 1e-9
    if when == "cut_gt":
        return cut_depth > float(seg["threshold"])
    if when == "cut_ge":
        return cut_depth >= float(seg["threshold"]) - 1e-9
    if when == "cut_lt":
        return cut_depth < float(seg["threshold"])
    if when == "cut_le":
        return cut_depth <= float(seg["threshold"]) + 1e-9
    if when == "fill_gt":
        return fill_depth > float(seg["threshold"])
    if when == "fill_ge":
        return fill_depth >= float(seg["threshold"]) - 1e-9
    if when == "fill_lt":
        return fill_depth < float(seg["threshold"])
    if when == "fill_le":
        return fill_depth <= float(seg["threshold"]) + 1e-9

    if when in ("rock_cut", "overburden_cut"):
        rk_name = seg.get("rock_surface", "rock")
        if rk_name not in samplers:
            raise ValueError(f"conditional '{when}' in {tname} references unknown rock_surface '{rk_name}'")
        z_rk = float(samplers[rk_name](float(n_pt), float(e_pt)))
        in_cut = cut_depth > 1e-9
        in_rock = in_cut and np.isfinite(z_rk) and (z_cur < min(z_gnd, z_rk) - 1e-9)
        return in_rock if when == "rock_cut" else (in_cut and not in_rock)

    raise ValueError(f"unknown conditional 'when' value '{when}' in {tname}")


def _expand_cond_list(segs, sta, side_sign, h_cur, z_cur, al, samplers, tname):
    """Recursively expand conditional segments in ``segs`` at a single station/side."""
    out = []
    for seg in segs:
        if seg.get("conditional"):
            matched = _eval_condition(seg, sta, side_sign, h_cur, z_cur, al, samplers, tname)
            branch = seg.get("then", []) if matched else seg.get("else", [])
            sub, h_cur, z_cur = _expand_cond_list(branch, sta, side_sign, h_cur, z_cur, al, samplers, tname)
            out.extend(sub)
        else:
            out.append(copy.deepcopy(seg))
            h_cur, z_cur = _advance_node(seg, tname, h_cur, z_cur)
    return out, h_cur, z_cur


def resolve_conditionals(spec, surfaces=None, *, step=None):
    """Expand ``"conditional": True`` template instructions into per-station templates.

    Supported ``"when"`` conditions (evaluated at the current node's station/offset/elevation):
      - ``"cut"``, ``"fill"``
      - ``"cut_gt"``, ``"cut_ge"``, ``"cut_lt"``, ``"cut_le"`` (with ``"threshold"`` in m)
      - ``"fill_gt"``, ``"fill_ge"``, ``"fill_lt"``, ``"fill_le"`` (with ``"threshold"`` in m)
      - ``"rock_cut"``, ``"overburden_cut"`` (with ``"surface"`` and ``"rock_surface"``)
      - ``"station_ge"``, ``"station_le"``, ``"station_between"`` (no surface needed)
    """
    tpl = spec.get("templates", {})
    orig_records = tpl.get("records", {})
    orig_positions = tpl.get("positions", [])
    has_cond = any(
        seg.get("conditional")
        for segs in orig_records.values()
        for seg in segs
    )
    if not has_cond or not orig_positions:
        return spec

    al, prof = _build_skeleton(spec)
    samplers = _make_samplers(surfaces)
    pos_sorted = sorted(orig_positions, key=lambda p: float(p["station"]))
    step_m = float(step if step is not None else spec.get("station_interval", 5.0))
    stations = _active_stations(orig_positions, step_m)

    out = copy.deepcopy(spec)
    new_records = {
        k: v for k, v in orig_records.items()
        if not any(s.get("conditional") for s in v)
    }
    new_positions = []

    for sta in stations:
        z_cl = 0.0 if prof is None else float(prof.elevation(sta))
        npos = {"station": sta, "left": None, "right": None}
        for side_key, side_sign in (("left", -1.0), ("right", 1.0)):
            tname = _active_template_at(pos_sorted, sta, side_key)
            if tname is None or tname not in orig_records:
                continue
            segs = orig_records[tname]
            if not any(s.get("conditional") for s in segs):
                npos[side_key] = tname
                continue
            resolved, _, _ = _expand_cond_list(segs, sta, side_sign, 0.0, z_cl, al, samplers, tname)
            rec_name = f"{tname}_C{sta:.3f}_{side_key[0].upper()}"
            new_records[rec_name] = resolved
            npos[side_key] = rec_name
        new_positions.append(npos)

    out["templates"]["records"] = new_records
    out["templates"]["positions"] = new_positions
    return out


def resolve_surface_drapes(spec, surfaces=None, *, step=None):
    """Expand ``"surface": "<name>"`` template instructions by draping onto a named TIN surface.

    Each surface-drape segment dict specifies:
      - ``"surface"``: key in ``surfaces`` dict (LandXML ``Surface`` or ``TinSampler``)
      - ``"to_offset"`` (absolute outward offset from CL, m) OR ``"width"`` (outward distance from previous node, m)
      - ``"sample_step"`` (optional, default ``1.0`` m): horizontal node spacing across the drape
      - ``"offset_z"`` (optional, default ``0.0`` m): vertical shift applied to sampled surface elevations
      - ``"code"`` (optional, default ``"SURF"``): point code for draped nodes
    """
    tpl = spec.get("templates", {})
    orig_records = tpl.get("records", {})
    orig_positions = tpl.get("positions", [])
    has_surf = any(
        "surface" in seg and not seg.get("conditional")
        for segs in orig_records.values()
        for seg in segs
    )
    if not has_surf or not orig_positions:
        return spec

    if not surfaces:
        raise ValueError("template contains 'surface' instruction but no 'surfaces' dict was provided")

    al, prof = _build_skeleton(spec)
    if prof is None:
        raise ValueError("template 'surface' instruction requires a vertical alignment")
    samplers = _make_samplers(surfaces)
    pos_sorted = sorted(orig_positions, key=lambda p: float(p["station"]))
    step_m = float(step if step is not None else spec.get("station_interval", 5.0))
    stations = _active_stations(orig_positions, step_m)

    out = copy.deepcopy(spec)
    new_records = {
        k: v for k, v in orig_records.items()
        if not any("surface" in s and not s.get("conditional") for s in v)
    }
    new_positions = []

    for sta in stations:
        z_cl = float(prof.elevation(sta))
        npos = {"station": sta, "left": None, "right": None}
        for side_key, side_sign in (("left", -1.0), ("right", 1.0)):
            tname = _active_template_at(pos_sorted, sta, side_key)
            if tname is None or tname not in orig_records:
                continue
            segs = orig_records[tname]
            if not any("surface" in s and not s.get("conditional") for s in segs):
                npos[side_key] = tname
                continue
            resolved = []
            h_cur = 0.0
            z_cur = z_cl
            for seg in segs:
                if "surface" not in seg or seg.get("conditional"):
                    resolved.append(copy.deepcopy(seg))
                    h_cur, z_cur = _advance_node(seg, tname, h_cur, z_cur)
                    continue

                sname = seg["surface"]
                if sname not in samplers:
                    raise ValueError(f"surface instruction in {tname} references unknown surface '{sname}'")
                sampler = samplers[sname]
                if "to_offset" in seg:
                    h_end = float(seg["to_offset"])
                elif "width" in seg:
                    h_end = h_cur + float(seg["width"])
                else:
                    raise ValueError(f"surface instruction in {tname} requires 'to_offset' or 'width'")
                if h_end <= h_cur + 1e-6:
                    continue

                sstep = float(seg.get("sample_step", 1.0))
                if sstep <= 0:
                    raise ValueError(f"sample_step must be positive in {tname}")
                dz_shift = float(seg.get("offset_z", 0.0))
                code = str(seg.get("code", "SURF"))
                meta = {
                    k: v for k, v in seg.items()
                    if k in ("gap", "apply_superelevation", "apply_widening", "apply_rollover", "rollover_grade")
                }

                # Sample offsets from h_cur + sstep .. h_end (always landing exactly on h_end)
                n_steps = max(1, int(math.ceil((h_end - h_cur) / sstep - 1e-9)))
                hs = np.linspace(h_cur, h_end, n_steps + 1)[1:]
                for h_pt in hs:
                    n_pt, e_pt = al.point(sta, side_sign * float(h_pt))
                    z_s = float(sampler(float(n_pt), float(e_pt)))
                    if np.isfinite(z_s):
                        z_next = z_s + dz_shift
                    elif "fallback_slope" in seg:
                        z_next = z_cur + (float(h_pt) - h_cur) * (float(seg["fallback_slope"]) / 100.0)
                    else:
                        z_next = z_cur  # hold last valid elevation outside TIN coverage
                    s_out = dict(meta)
                    s_out["h"] = float(h_pt) - h_cur
                    s_out["v"] = z_next - z_cur
                    s_out["code"] = code
                    resolved.append(s_out)
                    h_cur = float(h_pt)
                    z_cur = z_next

            rec_name = f"{tname}_SF{sta:.3f}_{side_key[0].upper()}"
            new_records[rec_name] = resolved
            npos[side_key] = rec_name
        new_positions.append(npos)

    out["templates"]["records"] = new_records
    out["templates"]["positions"] = new_positions
    return out
