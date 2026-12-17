"""Build Trimble RoadXML (.rxl) corridor files from PIs, PVIs, templates, reference lines, and slope tables."""
import copy
import csv
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from .stations import parse_sta


def _spiral_local(L, R, steps=200):
    """Local clothoid spiral coordinates (X along tangent, Y toward curve centre, theta)
    for spiral length ``L`` transitioning from infinite radius to radius ``R``."""
    if L <= 0.0:
        return 0.0, 0.0, 0.0
    theta = L / (2.0 * R)
    # Composite midpoint integration of cos(s^2 / (2*R*L)) and sin(...) -> < 1e-9 m error
    ds = L / steps
    s_mid = (np.arange(steps, dtype=float) + 0.5) * ds
    phi = (s_mid * s_mid) / (2.0 * R * L)
    x = float(np.sum(np.cos(phi)) * ds)
    y = float(np.sum(np.sin(phi)) * ds)
    return x, y, theta


def _pi_elements(pis, start_station=0.0):
    """Convert PI dicts into Straight, EntrySpiral, Arc, and ExitSpiral element dicts.

    Each interior PI with ``radius > 0`` may optionally specify ``spiral`` (symmetric entry & exit
    spiral length) or ``spiral_in`` / ``spiral_out`` (asymmetric clothoid spiral lengths).
    """
    if len(pis) < 2:
        raise ValueError("horizontal alignment requires at least 2 PIs")
    pts = [(float(p["north"]), float(p["east"]), p.get("radius")) for p in pis]
    legs = []
    for (n0, e0, _), (n1, e1, _) in zip(pts, pts[1:]):
        dn, de = n1 - n0, e1 - e0
        d = math.hypot(dn, de)
        if d <= 1e-9:
            raise ValueError("consecutive PIs cannot be coincident")
        az = math.atan2(de, dn) % (2.0 * math.pi)
        legs.append((d, az))

    curves = [None] * len(pts)
    for i in range(1, len(pts) - 1):
        r = pts[i][2]
        if r is None or r <= 0:
            continue
        r = float(r)
        pi_dict = pis[i]
        l_sym = float(pi_dict.get("spiral") or 0.0)
        l_in = float(pi_dict.get("spiral_in", l_sym) or 0.0)
        l_out = float(pi_dict.get("spiral_out", l_sym) or 0.0)
        if l_in < 0 or l_out < 0:
            raise ValueError(f"spiral length cannot be negative at PI {i + 1}")

        _, az_in = legs[i - 1]
        _, az_out = legs[i]
        delta = (az_out - az_in + math.pi) % (2.0 * math.pi) - math.pi
        theta = abs(delta)
        if theta < 1e-9:
            continue
        sgn = 1.0 if delta > 0 else -1.0
        direction = "Right" if delta > 0 else "Left"
        ni, ei, _ = pts[i]

        x1, y1, th1 = _spiral_local(l_in, r)
        x2, y2, th2 = _spiral_local(l_out, r)
        arc_theta = theta - th1 - th2
        if arc_theta < -1e-9:
            raise ValueError(
                f"spiral angles ({math.degrees(th1 + th2):.2f} deg) exceed PI deflection "
                f"({math.degrees(theta):.2f} deg) at PI {i + 1}"
            )
        arc_theta = max(0.0, arc_theta)
        arc_len = r * arc_theta

        p1 = y1 - r * (1.0 - math.cos(th1))
        k1 = x1 - r * math.sin(th1)
        p2 = y2 - r * (1.0 - math.cos(th2))
        k2 = x2 - r * math.sin(th2)

        sin_th = math.sin(theta)
        cos_th = math.cos(theta)
        t_in = k1 + ((r + p2) - (r + p1) * cos_th) / sin_th
        t_out = k2 + ((r + p1) - (r + p2) * cos_th) / sin_th

        ts = (ni - t_in * math.cos(az_in), ei - t_in * math.sin(az_in))
        st = (ni + t_out * math.cos(az_out), ei + t_out * math.sin(az_out))

        # SC = TS advanced by (x1 along az_in, sgn*y1 perpendicular right of az_in)
        sc = (
            ts[0] + x1 * math.cos(az_in) - sgn * y1 * math.sin(az_in),
            ts[1] + x1 * math.sin(az_in) + sgn * y1 * math.cos(az_in),
        )
        # CS = ST backed up by (x2 along -az_out, sgn*y2 perpendicular right of az_out)
        cs = (
            st[0] - x2 * math.cos(az_out) - sgn * y2 * math.sin(az_out),
            st[1] - x2 * math.sin(az_out) + sgn * y2 * math.cos(az_out),
        )
        az_sc = (az_in + sgn * th1) % (2.0 * math.pi)
        az_cs = (az_out - sgn * th2) % (2.0 * math.pi)

        curves[i] = dict(
            r=r, t_in=t_in, t_out=t_out, l_in=l_in, l_out=l_out, arc_len=arc_len,
            ts=ts, sc=sc, cs=cs, st=st,
            az_in=az_in, az_sc=az_sc, az_cs=az_cs, az_out=az_out,
            direction=direction,
        )

    elements = []
    sta = float(start_station)
    for i, (d, az) in enumerate(legs):
        c_prev = curves[i]
        c_next = curves[i + 1]
        t_prev = c_prev["t_out"] if c_prev else 0.0
        t_next = c_next["t_in"] if c_next else 0.0
        straight_len = d - t_prev - t_next
        if straight_len < -1e-6:
            raise ValueError(f"curve tangents overlap on leg {i + 1} (need {t_prev + t_next:.3f} m, leg is {d:.3f} m)")
        p_start = c_prev["st"] if c_prev else (pts[i][0], pts[i][1])
        p_end = c_next["ts"] if c_next else (pts[i + 1][0], pts[i + 1][1])
        if straight_len > 1e-6:
            elements.append(dict(
                tag="Straight", start_station=sta, start_az=math.degrees(az),
                start=p_start, end=p_end, length=straight_len,
            ))
            sta += straight_len
        if c_next:
            if c_next["l_in"] > 1e-6:
                elements.append(dict(
                    tag="EntrySpiral", start_station=sta, start_az=math.degrees(c_next["az_in"]),
                    end_az=math.degrees(c_next["az_sc"]),
                    start=c_next["ts"], end=c_next["sc"], length=c_next["l_in"],
                    direction=c_next["direction"], start_radius=None, end_radius=c_next["r"],
                ))
                sta += c_next["l_in"]
            if c_next["arc_len"] > 1e-6:
                elements.append(dict(
                    tag="Arc", start_station=sta, start_az=math.degrees(c_next["az_sc"]),
                    start=c_next["sc"], end=c_next["cs"], length=c_next["arc_len"],
                    direction=c_next["direction"], radius=c_next["r"],
                ))
                sta += c_next["arc_len"]
            if c_next["l_out"] > 1e-6:
                elements.append(dict(
                    tag="ExitSpiral", start_station=sta, start_az=math.degrees(c_next["az_cs"]),
                    end_az=math.degrees(c_next["az_out"]),
                    start=c_next["cs"], end=c_next["st"], length=c_next["l_out"],
                    direction=c_next["direction"], start_radius=c_next["r"], end_radius=None,
                ))
                sta += c_next["l_out"]
    return elements


def load_slope_table(path) -> list[dict]:
    """Read a shareable CSV superelevation/widening table.

    Expected header columns (case-insensitive): ``station`` (numeric or ``1+500.00``),
    ``left_slope`` (%), ``right_slope`` (%), and optional ``left_widening`` (m),
    ``right_widening`` (m). Returns a list of dicts ready for ``spec["superelevation"]``.
    """
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for raw in reader:
            row = {k.strip().lower(): (v.strip() if v is not None else "") for k, v in raw.items() if k}
            if not row.get("station"):
                continue
            st = parse_sta(row["station"])
            def _opt(key):
                val = row.get(key, "")
                return None if val == "" else float(val)
            rows.append({
                "station": st,
                "left_slope": _opt("left_slope"),
                "right_slope": _opt("right_slope"),
                "left_widening": _opt("left_widening") or 0.0,
                "right_widening": _opt("right_widening") or 0.0,
            })
    rows.sort(key=lambda r: r["station"])
    return rows


def save_slope_table(path, records) -> None:
    """Write a shareable CSV superelevation/widening table."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["station", "left_slope", "right_slope", "left_widening", "right_widening"])
        for r in records:
            if isinstance(r, dict):
                vals = (
                    r["station"],
                    "" if r.get("left_slope") is None else r["left_slope"],
                    "" if r.get("right_slope") is None else r["right_slope"],
                    r.get("left_widening", 0.0) or 0.0,
                    r.get("right_widening", 0.0) or 0.0,
                )
            else:
                vals = (
                    r[0],
                    "" if len(r) < 2 or r[1] is None else r[1],
                    "" if len(r) < 3 or r[2] is None else r[2],
                    0.0 if len(r) < 4 or r[3] is None else r[3],
                    0.0 if len(r) < 5 or r[4] is None else r[4],
                )
            w.writerow(vals)


def sample_reference_line(alignment, ref_obj):
    """Project a 2D/3D polyline or ``PlanFeature`` onto ``alignment`` as ``(stations, offsets, elevations)``.

    ``ref_obj`` may be a ``PlanFeature`` (with ``.points``) or any sequence of ``(N, E)`` or
    ``(N, E, Z)`` points. Returns three 1D NumPy arrays sorted by increasing station;
    ``elevations`` is ``np.nan`` for 2D inputs.
    """
    raw = ref_obj.points if hasattr(ref_obj, "points") else ref_obj
    arr = np.asarray(raw, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) < 2:
        raise ValueError("reference line requires at least 2 points of shape (N, 2) or (N, 3)")
    stas = np.empty(len(arr), dtype=float)
    offs = np.empty(len(arr), dtype=float)
    for i in range(len(arr)):
        stas[i], offs[i] = alignment.station_offset(float(arr[i, 0]), float(arr[i, 1]))
    zs = arr[:, 2].astype(float) if arr.shape[1] >= 3 else np.full(len(arr), np.nan, dtype=float)
    order = np.argsort(stas)
    stas, offs, zs = stas[order], offs[order], zs[order]
    # Deduplicate stations closer than 1e-6 m
    keep = np.ones(len(stas), dtype=bool)
    keep[1:] = np.diff(stas) > 1e-6
    return stas[keep], offs[keep], zs[keep]


def _eval_ref(ref_data, sta, tol=1e-4):
    stas, offs, zs = ref_data
    if sta < stas[0] - tol or sta > stas[-1] + tol:
        return None
    s_c = float(np.clip(sta, stas[0], stas[-1]))
    o = float(np.interp(s_c, stas, offs))
    if np.all(np.isnan(zs)):
        z = None
    else:
        valid = ~np.isnan(zs)
        z = float(np.interp(s_c, stas[valid], zs[valid]))
    return o, z


def resolve_reference_lines(spec, ref_lines, *, step=None):
    """Expand template segments containing ``"ref": "<name>"`` into per-station templates
    driven by external 2D/3D reference polylines.

    Supported ``"ref_mode"`` values on a segment dict:
      - ``"offset"`` (default): override horizontal distance to match the reference line's
        offset at each station; elevation still comes from ``slope`` / ``ratio`` / ``v``.
      - ``"offset_z"`` (or ``"3d"``): override both horizontal offset and elevation to land
        directly on the 3D reference line.
      - ``"z"`` (or ``"elevation"``): keep horizontal distance ``h``, override elevation
        from the 3D reference line.

    Stations outside a reference line's coverage fall back to the segment's default
    ``h`` / ``v`` / ``slope`` / ``ratio``.
    """
    from .roadxml import Alignment, Profile

    if not ref_lines:
        return copy.deepcopy(spec)

    # Build horizontal + vertical skeleton to reuse exact Alignment & Profile math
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

    projected = {name: sample_reference_line(al, obj) for name, obj in ref_lines.items()}

    tpl = spec.get("templates", {})
    orig_records = tpl.get("records", {})
    orig_positions = tpl.get("positions", [])
    if not orig_positions:
        return copy.deepcopy(spec)

    # Active station spans where templates are applied
    pos_sorted = sorted(orig_positions, key=lambda p: float(p["station"]))
    step_m = float(step if step is not None else spec.get("station_interval", 2.0))

    # Gather all sample stations within active spans (between consecutive non-None positions)
    sample_set = {round(float(p["station"]), 6) for p in pos_sorted}
    for p0, p1 in zip(pos_sorted, pos_sorted[1:]):
        s0, s1 = float(p0["station"]), float(p1["station"])
        if (p0.get("left") is None and p0.get("right") is None) or (p1.get("left") is None and p1.get("right") is None):
            continue
        s = math.ceil(s0 / step_m) * step_m
        while s < s1 - 1e-6:
            sample_set.add(round(s, 6))
            s += step_m
        for stas, _, _ in projected.values():
            for rs in stas:
                if s0 + 0.005 < rs < s1 - 0.005:
                    sample_set.add(round(float(rs), 6))

    ordered = sorted(sample_set)
    # Merge stations closer than 5 mm (always preserve original positioning stations)
    orig_sta_set = {round(float(p["station"]), 6) for p in pos_sorted}
    stations = []
    for st in ordered:
        if not stations or st in orig_sta_set or (st - stations[-1] >= 0.005):
            stations.append(st)

    def _active_tname(st, side_key):
        # Exact match first
        for p in pos_sorted:
            if abs(float(p["station"]) - st) < 1e-6:
                return p.get(side_key)
        # Bracket match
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
        for side_key, tag in (("left", "L"), ("right", "R")):
            tname = _active_tname(st, side_key)
            if tname is None:
                continue
            base_segs = orig_records[tname]
            uses_ref = any("ref" in seg for seg in base_segs)
            if not uses_ref:
                new_records[tname] = copy.deepcopy(base_segs)
                pos_entry[side_key] = tname
                continue

            cur_off = 0.0
            cur_z = zc
            resolved_segs = []
            for seg in base_segs:
                s_out = {k: v for k, v in seg.items() if k not in ("ref", "ref_mode")}
                rname = seg.get("ref")
                mode = str(seg.get("ref_mode", "offset")).lower()
                hit = _eval_ref(projected[rname], st) if (rname and rname in projected) else None

                if hit is not None:
                    ref_off, ref_z = hit
                    if mode in ("offset", "offset_z", "3d"):
                        dh = max(abs(ref_off) - cur_off, 1e-4)
                        s_out["h"] = dh
                        if mode in ("offset_z", "3d"):
                            if ref_z is None:
                                raise ValueError(f"reference line {rname!r} has no Z for ref_mode={mode!r}")
                            s_out.pop("slope", None)
                            s_out.pop("ratio", None)
                            s_out["v"] = ref_z - cur_z
                    elif mode in ("z", "elevation"):
                        if ref_z is None:
                            raise ValueError(f"reference line {rname!r} has no Z for ref_mode={mode!r}")
                        s_out.pop("slope", None)
                        s_out.pop("ratio", None)
                        s_out["v"] = ref_z - cur_z
                    else:
                        raise ValueError(f"unknown ref_mode {mode!r}")

                dh_final = float(s_out["h"])
                dv_final = _seg_dv(s_out, dh_final)
                cur_off += dh_final
                cur_z += dv_final
                resolved_segs.append(s_out)

            r_tname = f"{tname}_S{int(round(st * 100)):06d}_{tag}"
            new_records[r_tname] = resolved_segs
            pos_entry[side_key] = r_tname

        new_positions.append(pos_entry)

    out_spec = copy.deepcopy(spec)
    out_spec["templates"] = {"records": new_records, "positions": new_positions}
    return out_spec


def expand_templates(spec):
    """Expand reusable ``subtemplates`` (``{"include": "NAME"}``) and ``mirror`` / ``both``
    shortcuts in ``spec["templates"]``. Returns a deep-copied spec ready for ``build_rxl``.
    """
    out = copy.deepcopy(spec)
    tpl = out.get("templates")
    if not tpl:
        return out

    subs = tpl.get("subtemplates") or {}
    records = tpl.get("records") or {}

    def _expand_segs(segs, stack=()):
        res = []
        for seg in segs:
            if "include" in seg:
                sname = seg["include"]
                if sname in stack:
                    raise ValueError(f"cyclic subtemplate include: {' -> '.join(stack + (sname,))}")
                if sname in subs:
                    src_segs = subs[sname]
                elif sname in records:
                    src_segs = records[sname]
                else:
                    raise KeyError(f"unknown subtemplate {sname!r}")
                res.extend(_expand_segs(src_segs, stack + (sname,)))
            else:
                res.append(copy.deepcopy(seg))
        return res

    expanded_records = {tname: _expand_segs(segs, (tname,)) for tname, segs in records.items()}
    tpl["records"] = expanded_records
    tpl.pop("subtemplates", None)

    expanded_positions = []
    for pos in tpl.get("positions") or []:
        p = copy.deepcopy(pos)
        if "both" in p:
            both_name = p.pop("both")
            p["left"] = both_name
            p["right"] = both_name
        if p.pop("mirror", False):
            lt, rt = p.get("left"), p.get("right")
            if lt is not None and rt is None:
                p["right"] = lt
            elif rt is not None and lt is None:
                p["left"] = rt
        expanded_positions.append(p)
    tpl["positions"] = expanded_positions
    return out


def _seg_slope_pct(seg, tname):
    """Return signed cross-slope (%) from a segment dict containing ``slope`` or ``ratio``."""
    if "slope" in seg:
        slope_pct = float(seg["slope"])
    else:
        ratio = float(seg["ratio"])
        if abs(ratio) < 1e-12:
            raise ValueError(f"ratio cannot be zero in template {tname}")
        slope_pct = 100.0 / ratio
    return slope_pct


def _resolve_target_elevations(spec):
    """Expand template segments containing target ``elev``/``elevation`` into relative ``v`` per station."""
    tpl = spec.get("templates", {})
    orig_records = tpl.get("records", {})
    orig_positions = tpl.get("positions", [])
    has_elev = any(
        ("elev" in seg or "elevation" in seg)
        for segs in orig_records.values()
        for seg in segs
    )
    if not has_elev or not orig_positions:
        return spec

    from .roadxml import Profile

    skel = {
        "name": spec.get("name", "CORRIDOR"),
        "station_interval": spec.get("station_interval", 5.0),
        "horizontal": spec["horizontal"],
        "vertical": spec.get("vertical", {}),
    }
    root = ET.fromstring(build_rxl(skel))
    va = root.find("VerticalAlignment")
    if va is None:
        raise ValueError("target 'elev'/'elevation' in templates requires a vertical alignment")
    prof = Profile(va)

    out = copy.deepcopy(spec)
    new_records = {
        k: v for k, v in orig_records.items()
        if not any("elev" in s or "elevation" in s for s in v)
    }
    new_positions = []

    for pos in orig_positions:
        sta = float(pos["station"])
        z_cl = float(prof.elevation(sta))
        npos = dict(pos)
        for side_key in ("left", "right"):
            tname = pos.get(side_key)
            if tname is None or tname not in orig_records:
                continue
            segs = orig_records[tname]
            if not any("elev" in s or "elevation" in s for s in segs):
                continue
            resolved_segs = []
            z_cur = z_cl
            for seg in segs:
                s = dict(seg)
                if "elev" in s or "elevation" in s:
                    target_z = float(s.pop("elev") if "elev" in s else s.pop("elevation"))
                    s["v"] = target_z - z_cur
                    z_cur = target_z
                elif "v" in s:
                    z_cur += float(s["v"])
                elif ("slope" in s or "ratio" in s) and "h" in s:
                    z_cur += float(s["h"]) * (_seg_slope_pct(s, tname) / 100.0)
                resolved_segs.append(s)
            rec_name = f"{tname}_S{sta:.3f}_{side_key[0].upper()}"
            new_records[rec_name] = resolved_segs
            npos[side_key] = rec_name
        new_positions.append(npos)

    out["templates"]["records"] = new_records
    out["templates"]["positions"] = new_positions
    return out


def _seg_dh_dv(seg, tname):
    """Return ``(dh, dv)`` for an already-resolved template segment (relative to previous node)."""
    if seg.get("sideslope"):
        return 0.0, 0.0
    if ("slope" in seg or "ratio" in seg) and "h" not in seg and "v" in seg:
        v = float(seg["v"])
        slope_pct = _seg_slope_pct(seg, tname)
        if abs(slope_pct) < 1e-12:
            raise ValueError(f"slope cannot be zero for SlopeAndVerticalDistance in template {tname}")
        return abs(v / (slope_pct / 100.0)), v
    if "slope" in seg or "ratio" in seg:
        h = float(seg["h"])
        slope_pct = _seg_slope_pct(seg, tname)
        return h, h * (slope_pct / 100.0)
    return float(seg["h"]), float(seg["v"])


def _slope_param_pct(seg, slope_key, ratio_key, tname):
    if slope_key in seg:
        return float(seg[slope_key])
    if ratio_key in seg:
        r = float(seg[ratio_key])
        if abs(r) < 1e-12:
            raise ValueError(f"{ratio_key} cannot be zero in template {tname}")
        return 100.0 / r
    raise ValueError(f"slope_slope segment in {tname} requires '{slope_key}' or '{ratio_key}'")


def _resolve_slope_slope_segs(segs, tname, z_cl=0.0):
    """Resolve ``"slope_slope": True`` segments in a single template list into standard ``(h, v)`` segments."""
    out = []
    # Track placed nodes as (offset_from_CL, elev): index 0 is CL
    nodes = [("CL", 0.0, z_cl)]
    by_code = {"CL": (0.0, z_cl)}

    def _lookup_node(code_key, idx_key, default_prev=False):
        if code_key in seg:
            c = str(seg[code_key])
            if c not in by_code:
                raise ValueError(f"slope_slope in {tname}: node code '{c}' not found before this segment")
            return by_code[c]
        if idx_key in seg:
            idx = int(seg[idx_key])
            return nodes[idx][1], nodes[idx][2]
        if default_prev:
            return nodes[-1][1], nodes[-1][2]
        raise ValueError(f"slope_slope in {tname} requires '{code_key}', '{idx_key}', or explicit target point")

    for seg in segs:
        if not seg.get("slope_slope"):
            dh, dv = _seg_dh_dv(seg, tname)
            h_new = nodes[-1][1] + dh
            z_new = nodes[-1][2] + dv
            code = str(seg.get("code", ""))
            nodes.append((code, h_new, z_new))
            if code:
                by_code[code] = (h_new, z_new)
            out.append(seg)
            continue

        h1, z1 = _lookup_node("from_code", "from_index", default_prev=True)
        if "to_offset" in seg:
            h2 = float(seg["to_offset"])
            if "to_elev" in seg:
                z2 = float(seg["to_elev"])
            elif "to_v" in seg:
                z2 = z_cl + float(seg["to_v"])
            else:
                raise ValueError(f"slope_slope in {tname} with 'to_offset' requires 'to_elev' or 'to_v'")
        else:
            h2, z2 = _lookup_node("to_code", "to_index", default_prev=False)

        m1 = _slope_param_pct(seg, "slope1", "ratio1", tname) / 100.0
        m2 = _slope_param_pct(seg, "slope2", "ratio2", tname) / 100.0
        if abs(m1 - m2) < 1e-12:
            raise ValueError(f"slope_slope in {tname} has parallel slopes ({m1 * 100:.4g}% == {m2 * 100:.4g}%)")

        h_int = ((z2 - z1) + m1 * h1 - m2 * h2) / (m1 - m2)
        z_int = z1 + m1 * (h_int - h1)
        dh = h_int - nodes[-1][1]
        dv = z_int - nodes[-1][2]

        resolved = {
            k: v for k, v in seg.items()
            if k not in (
                "slope_slope", "from_code", "from_index", "to_code", "to_index",
                "to_offset", "to_elev", "to_v", "slope1", "ratio1", "slope2", "ratio2",
            )
        }
        resolved["h"] = dh
        resolved["v"] = dv
        code = str(resolved.get("code", ""))
        nodes.append((code, h_int, z_int))
        if code:
            by_code[code] = (h_int, z_int)
        out.append(resolved)
    return out


def _resolve_slope_slope(spec):
    """Expand ``"slope_slope": True`` template segments into standard ``(h, v)`` segments."""
    tpl = spec.get("templates", {})
    orig_records = tpl.get("records", {})
    orig_positions = tpl.get("positions", [])
    has_ss = any(
        seg.get("slope_slope")
        for segs in orig_records.values()
        for seg in segs
    )
    if not has_ss:
        return spec

    needs_profile = any(
        seg.get("slope_slope") and "to_elev" in seg
        for segs in orig_records.values()
        for seg in segs
    )

    out = copy.deepcopy(spec)
    if not needs_profile:
        out["templates"]["records"] = {
            tname: _resolve_slope_slope_segs(segs, tname, z_cl=0.0)
            for tname, segs in orig_records.items()
        }
        return out

    from .roadxml import Profile

    skel = {
        "name": spec.get("name", "CORRIDOR"),
        "station_interval": spec.get("station_interval", 5.0),
        "horizontal": spec["horizontal"],
        "vertical": spec.get("vertical", {}),
    }
    root = ET.fromstring(build_rxl(skel))
    va = root.find("VerticalAlignment")
    if va is None:
        raise ValueError("slope_slope with 'to_elev' requires a vertical alignment")
    prof = Profile(va)

    new_records = {
        k: v for k, v in orig_records.items()
        if not any(s.get("slope_slope") for s in v)
    }
    new_positions = []
    for pos in orig_positions:
        sta = float(pos["station"])
        z_cl = float(prof.elevation(sta))
        npos = dict(pos)
        for side_key in ("left", "right"):
            tname = pos.get(side_key)
            if tname is None or tname not in orig_records:
                continue
            segs = orig_records[tname]
            if not any(s.get("slope_slope") for s in segs):
                continue
            rec_name = f"{tname}_SS{sta:.3f}_{side_key[0].upper()}"
            new_records[rec_name] = _resolve_slope_slope_segs(segs, tname, z_cl=z_cl)
            npos[side_key] = rec_name
        new_positions.append(npos)

    out["templates"]["records"] = new_records
    out["templates"]["positions"] = new_positions
    return out


def build_rxl(spec, *, ref_lines=None, ref_step=None, surfaces=None, surface_step=None, daylight=None):
    """Build a Trimble RoadXML 6.4 string from a corridor spec dict.

    Optional pre-processors:
      - ``subtemplates`` / ``include`` / ``mirror`` / ``both`` in ``spec["templates"]`` are
        expanded automatically via ``expand_templates``.
      - ``ref_lines``: dict of ``name -> PlanFeature | [(N, E[, Z]), ...]`` for ``"ref"`` nodes.
      - ``surfaces``: dict of ``name -> Surface | TinSampler`` for ``"conditional": True``
        and ``"surface": "<name>"`` (drape) template instructions.
      - Target ``elev`` / ``elevation`` on template segments (with ``slope``/``ratio`` or ``h``)
        are resolved against the vertical alignment at each template station.
      - ``"slope_slope": True`` segments solve the 2D intersection of two slopes projected from
        two template nodes (or an explicit ``to_offset`` + ``to_elev``/``to_v`` anchor).
      - ``daylight``: dict of kwargs passed to ``resolve_daylight(spec, **daylight)`` for
        ``"sideslope": True`` template segments (must include ``target_surface``).
        Without ``daylight``, ``"sideslope": True`` emits native ``<SideSlope>`` RoadXML tags.
    """
    from .template_rules import resolve_conditionals, resolve_surface_drapes

    spec = expand_templates(spec)
    if ref_lines:
        spec = resolve_reference_lines(spec, ref_lines, step=ref_step)
    spec = resolve_conditionals(spec, surfaces=surfaces, step=surface_step)
    spec = _resolve_target_elevations(spec)
    spec = _resolve_slope_slope(spec)
    spec = resolve_surface_drapes(spec, surfaces=surfaces, step=surface_step)
    if daylight:
        from .daylight import resolve_daylight
        spec = resolve_daylight(spec, **daylight)
    name = spec.get("name", "CORRIDOR")
    interval = float(spec.get("station_interval", 5.0))
    horiz = spec["horizontal"]
    start_sta = float(horiz.get("start_station", 0.0))
    elements = _pi_elements(horiz["pis"], start_station=start_sta)
    end_sta = elements[-1]["start_station"] + elements[-1]["length"]
    start_n, start_e = elements[0]["start"]

    out = [
        '<?xml version="1.0" encoding="utf-8"?>',
        '<TrimbleRoad version="6.4" product="Trimble Business Center" productVersion="45.0" '
        'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
        'xsi:schemaLocation="http://www.trimble.com/schema/RoadXML/6_4 '
        'http://www.trimble.com/schema/RoadXML/6_4/RoadXMLSchema-6.4.xsd">',
        f'  <Name>{escape(name)}</Name>',
        f'  <StationInterval>{interval:.8f}</StationInterval>',
        '  <Type>Road</Type>',
        '  <HorizontalAlignment spiralType="Clothoid">',
        f'    <StartStation>{start_sta:.8f}</StartStation>',
        f'    <EndStation>{end_sta:.8f}</EndStation>',
        '    <StartPoint>',
        '      <KeyinMethod>UserDefinedCoordinates</KeyinMethod>',
        f'      <StartStation>{start_sta:.8f}</StartStation>',
        '      <StartCoordinate>',
        f'        <North>{start_n:.8f}</North>',
        f'        <East>{start_e:.8f}</East>',
        '      </StartCoordinate>',
        '    </StartPoint>',
    ]
    for el in elements:
        n0, e0 = el["start"]
        n1, e1 = el["end"]
        s_a = el["start_station"]
        s_b = s_a + el["length"]
        az0 = el["start_az"]
        if el["tag"] == "Straight":
            out += [
                '    <Straight>',
                '      <KeyinMethod>AzimuthAndLength</KeyinMethod>',
                f'      <StartStation>{s_a:.8f}</StartStation>',
                f'      <StartAzimuth>{az0:.8f}</StartAzimuth>',
                '      <StartCoordinate>',
                f'        <North>{n0:.8f}</North>',
                f'        <East>{e0:.8f}</East>',
                '      </StartCoordinate>',
                f'      <Length>{el["length"]:.8f}</Length>',
                f'      <EndStation>{s_b:.8f}</EndStation>',
                f'      <EndAzimuth>{az0:.8f}</EndAzimuth>',
                '      <EndCoordinate>',
                f'        <North>{n1:.8f}</North>',
                f'        <East>{e1:.8f}</East>',
                '      </EndCoordinate>',
                '    </Straight>',
            ]
        elif el["tag"] == "Arc":
            angle = math.degrees(el["length"] / el["radius"])
            sign = 1.0 if el["direction"] == "Right" else -1.0
            az1 = (az0 + sign * angle) % 360.0
            out += [
                '    <Arc>',
                '      <KeyinMethod>RadiusAndLength</KeyinMethod>',
                f'      <StartStation>{s_a:.8f}</StartStation>',
                f'      <StartAzimuth>{az0:.8f}</StartAzimuth>',
                '      <StartCoordinate>',
                f'        <North>{n0:.8f}</North>',
                f'        <East>{e0:.8f}</East>',
                '      </StartCoordinate>',
                f'      <Direction>{el["direction"]}</Direction>',
                f'      <Length>{el["length"]:.8f}</Length>',
                f'      <Radius>{el["radius"]:.8f}</Radius>',
                f'      <Angle>{angle:.8f}</Angle>',
                f'      <EndStation>{s_b:.8f}</EndStation>',
                f'      <EndAzimuth>{az1:.8f}</EndAzimuth>',
                '      <EndCoordinate>',
                f'        <North>{n1:.8f}</North>',
                f'        <East>{e1:.8f}</East>',
                '      </EndCoordinate>',
                '    </Arc>',
            ]
        else:  # EntrySpiral or ExitSpiral
            sr_tag = '      <StartRadius />' if el["start_radius"] is None else f'      <StartRadius>{el["start_radius"]:.8f}</StartRadius>'
            er_tag = '      <EndRadius />' if el["end_radius"] is None else f'      <EndRadius>{el["end_radius"]:.8f}</EndRadius>'
            r_fin = el["end_radius"] if el["end_radius"] is not None else el["start_radius"]
            a_param = math.sqrt(r_fin * el["length"])
            out += [
                f'    <{el["tag"]}>',
                '      <KeyinMethod>LengthAndRadius</KeyinMethod>',
                f'      <StartStation>{s_a:.8f}</StartStation>',
                f'      <StartAzimuth>{az0:.8f}</StartAzimuth>',
                '      <StartCoordinate>',
                f'        <North>{n0:.8f}</North>',
                f'        <East>{e0:.8f}</East>',
                '      </StartCoordinate>',
                f'      <Direction>{el["direction"]}</Direction>',
                f'      <Length>{el["length"]:.8f}</Length>',
                sr_tag,
                er_tag,
                f'      <AParameter>{a_param:.8f}</AParameter>',
                f'      <EndStation>{s_b:.8f}</EndStation>',
                f'      <EndAzimuth>{el["end_az"]:.8f}</EndAzimuth>',
                '      <EndCoordinate>',
                f'        <North>{n1:.8f}</North>',
                f'        <East>{e1:.8f}</East>',
                '      </EndCoordinate>',
                f'    </{el["tag"]}>',
            ]
    out.append('  </HorizontalAlignment>')

    vpis = spec.get("vertical", {}).get("vpis", [])
    if vpis:
        pts = [(float(v["station"]), float(v["elevation"]), float(v.get("length", 0.0) or 0.0)) for v in vpis]
        if any(b[0] <= a[0] for a, b in zip(pts, pts[1:])):
            raise ValueError("VPI stations must increase")
        if pts[0][2] > 0 or pts[-1][2] > 0:
            raise ValueError("first and last VPI cannot have a vertical curve")
        out += [
            '  <VerticalAlignment>',
            f'    <StartStation>{pts[0][0]:.8f}</StartStation>',
            f'    <EndStation>{pts[-1][0]:.8f}</EndStation>',
        ]
        for i, (si, zi, lvc) in enumerate(pts):
            g_in = None if i == 0 else (zi - pts[i - 1][1]) / (si - pts[i - 1][0]) * 100.0
            g_out = 0.0 if i == len(pts) - 1 else (pts[i + 1][1] - zi) / (pts[i + 1][0] - si) * 100.0
            if lvc > 0:
                bvc = si - lvc / 2.0
                evc = si + lvc / 2.0
                z_bvc = zi - (g_in / 100.0) * (lvc / 2.0)
                z_evc = zi + (g_out / 100.0) * (lvc / 2.0)
                out += [
                    '    <VerticalParabola>',
                    '      <KeyinMethod>VPI</KeyinMethod>',
                    '      <IntersectionPoint>',
                    f'        <Station>{si:.8f}</Station>',
                    f'        <Elevation>{zi:.8f}</Elevation>',
                    '      </IntersectionPoint>',
                    f'      <Length>{lvc:.8f}</Length>',
                    '      <StartPoint>',
                    f'        <Station>{bvc:.8f}</Station>',
                    f'        <Elevation>{z_bvc:.8f}</Elevation>',
                    '      </StartPoint>',
                    '      <EndPoint>',
                    f'        <Station>{evc:.8f}</Station>',
                    f'        <Elevation>{z_evc:.8f}</Elevation>',
                    '      </EndPoint>',
                ]
                if g_in * g_out < 0:
                    dx = -g_in / ((g_out - g_in) / lvc)
                    s_ss = bvc + dx
                    z_ss = z_bvc + (g_in / 100.0) * dx + ((g_out - g_in) / (200.0 * lvc)) * dx * dx
                    out += [
                        '      <SagSummitPoint>',
                        f'        <Station>{s_ss:.8f}</Station>',
                        f'        <Elevation>{z_ss:.8f}</Elevation>',
                        '      </SagSummitPoint>',
                    ]
                out += [
                    f'      <GradeIn>{g_in:.8f}</GradeIn>',
                    f'      <GradeOut>{g_out:.8f}</GradeOut>',
                ]
                if abs(g_out - g_in) > 1e-12:
                    out.append(f'      <KFactor>{lvc / abs(g_out - g_in):.8f}</KFactor>')
                out.append('    </VerticalParabola>')
            else:
                gin_tag = '      <GradeIn />' if g_in is None else f'      <GradeIn>{g_in:.8f}</GradeIn>'
                out += [
                    '    <VerticalPoint>',
                    '      <KeyinMethod>VPI</KeyinMethod>',
                    '      <IntersectionPoint>',
                    f'        <Station>{si:.8f}</Station>',
                    f'        <Elevation>{zi:.8f}</Elevation>',
                    '      </IntersectionPoint>',
                    gin_tag,
                    f'      <GradeOut>{g_out:.8f}</GradeOut>',
                    '    </VerticalPoint>',
                ]
        out.append('  </VerticalAlignment>')

    tpl = spec.get("templates", {})
    records = tpl.get("records", {})
    for tname, segs in records.items():
        out += ['  <TemplateRecord>', f'    <Name>{escape(tname)}</Name>']
        for seg in segs:
            code = escape(seg.get("code", ""))
            se_str = "true" if seg.get("apply_superelevation") else "false"
            w_str = "true" if seg.get("apply_widening") else "false"
            ro_str = "true" if seg.get("apply_rollover") else "false"
            ro_val = seg.get("rollover_grade")
            ro_tag = '      <RolloverGrade />' if ro_val is None else f'      <RolloverGrade>{float(ro_val):.8f}</RolloverGrade>'
            gap_str = "true" if seg.get("gap") else "false"
            if seg.get("sideslope"):
                cut_val = seg.get("cut_slope")
                if cut_val is None and seg.get("cut_ratio") is not None:
                    cr = float(seg["cut_ratio"])
                    if abs(cr) < 1e-12:
                        raise ValueError(f"cut_ratio cannot be zero in template {tname}")
                    cut_val = 100.0 / abs(cr)
                fill_val = seg.get("fill_slope")
                if fill_val is None and seg.get("fill_ratio") is not None:
                    fr = float(seg["fill_ratio"])
                    if abs(fr) < 1e-12:
                        raise ValueError(f"fill_ratio cannot be zero in template {tname}")
                    fill_val = -100.0 / abs(fr)
                ditch_val = seg.get("cut_ditch_width", seg.get("ditch_width"))
                out += [
                    '    <SideSlope>',
                    f'      <Code>{code}</Code>',
                    f'      <ApplySuperelevation>{se_str}</ApplySuperelevation>',
                    f'      <ApplyWidening>{w_str}</ApplyWidening>',
                ]
                if cut_val is not None:
                    out.append(f'      <CutSlope>{float(cut_val):.8f}</CutSlope>')
                if fill_val is not None:
                    out.append(f'      <FillSlope>{float(fill_val):.8f}</FillSlope>')
                if ditch_val is not None:
                    out.append(f'      <CutDitchWidth>{float(ditch_val):.8f}</CutDitchWidth>')
                out += [
                    f'      <ApplyRollover>{ro_str}</ApplyRollover>',
                    ro_tag,
                    f'      <CreateGap>{gap_str}</CreateGap>',
                    '    </SideSlope>',
                ]
            elif ("slope" in seg or "ratio" in seg) and "h" not in seg and "v" in seg:
                v = float(seg["v"])
                slope_pct = _seg_slope_pct(seg, tname)
                if abs(slope_pct) < 1e-12:
                    raise ValueError(f"slope cannot be zero for SlopeAndVerticalDistance in template {tname}")
                out += [
                    '    <SlopeAndVerticalDistance>',
                    f'      <Code>{code}</Code>',
                    f'      <ApplySuperelevation>{se_str}</ApplySuperelevation>',
                    f'      <ApplyWidening>{w_str}</ApplyWidening>',
                    f'      <CrossSlope>{slope_pct:.8f}</CrossSlope>',
                    f'      <VerticalDistance>{v:.8f}</VerticalDistance>',
                    f'      <ApplyRollover>{ro_str}</ApplyRollover>',
                    ro_tag,
                    f'      <CreateGap>{gap_str}</CreateGap>',
                    '    </SlopeAndVerticalDistance>',
                ]
            elif "slope" in seg or "ratio" in seg:
                h = float(seg["h"])
                slope_pct = _seg_slope_pct(seg, tname)
                out += [
                    '    <CrossSlopeAndOffset>',
                    f'      <Code>{code}</Code>',
                    f'      <ApplySuperelevation>{se_str}</ApplySuperelevation>',
                    f'      <ApplyWidening>{w_str}</ApplyWidening>',
                    f'      <HorizontalDistance>{h:.8f}</HorizontalDistance>',
                    f'      <CrossSlope>{slope_pct:.8f}</CrossSlope>',
                    f'      <ApplyRollover>{ro_str}</ApplyRollover>',
                    ro_tag,
                    f'      <CreateGap>{gap_str}</CreateGap>',
                    '    </CrossSlopeAndOffset>',
                ]
            else:
                h = float(seg["h"])
                v = float(seg["v"])
                out += [
                    '    <DistanceAndVerticalDistance>',
                    f'      <Code>{code}</Code>',
                    f'      <ApplySuperelevation>{se_str}</ApplySuperelevation>',
                    f'      <ApplyWidening>{w_str}</ApplyWidening>',
                    f'      <HorizontalDistance>{h:.8f}</HorizontalDistance>',
                    f'      <VerticalDistance>{v:.8f}</VerticalDistance>',
                    f'      <ApplyRollover>{ro_str}</ApplyRollover>',
                    ro_tag,
                    f'      <CreateGap>{gap_str}</CreateGap>',
                    '    </DistanceAndVerticalDistance>',
                ]
        out.append('  </TemplateRecord>')

    positions = tpl.get("positions", [])
    if positions:
        out.append('  <TemplatePositioning>')
        for p in positions:
            def _side_xml(val):
                if val is None:
                    return ['        <Type>None</Type>']
                return ['        <Type>UserDefined</Type>', f'        <Name>{escape(val)}</Name>']
            out += [
                '    <ApplyTemplates>',
                f'      <Station>{float(p["station"]):.8f}</Station>',
                '      <LeftSide>',
                *_side_xml(p.get("left")),
                '      </LeftSide>',
                '      <RightSide>',
                *_side_xml(p.get("right")),
                '      </RightSide>',
                '    </ApplyTemplates>',
            ]
        out.append('  </TemplatePositioning>')

    se_rows = spec.get("superelevation") or []
    if se_rows:
        out.append('  <SuperelevationAndWidening>')
        for r in se_rows:
            st = float(r["station"])
            out += ['    <SuperelevationWideningRecord>', f'      <Station>{st:.8f}</Station>']
            if r.get("left_slope") is not None:
                out.append(f'      <LeftCrossSlope>{float(r["left_slope"]):.8f}</LeftCrossSlope>')
            if r.get("right_slope") is not None:
                out.append(f'      <RightCrossSlope>{float(r["right_slope"]):.8f}</RightCrossSlope>')
            if r.get("left_widening"):
                out.append(f'      <LeftWidening>{float(r["left_widening"]):.8f}</LeftWidening>')
            if r.get("right_widening"):
                out.append(f'      <RightWidening>{float(r["right_widening"]):.8f}</RightWidening>')
            out.append('    </SuperelevationWideningRecord>')
        out.append('  </SuperelevationAndWidening>')

    out.append('</TrimbleRoad>')
    return '\n'.join(out) + '\n'


def write_rxl(path, spec, *, ref_lines=None, ref_step=None, surfaces=None, surface_step=None, daylight=None):
    """Write a Trimble RoadXML (.rxl) file from a corridor spec dict."""
    with open(path, 'w', encoding='utf-8', newline='\r\n') as fh:
        fh.write(
            build_rxl(
                spec,
                ref_lines=ref_lines,
                ref_step=ref_step,
                surfaces=surfaces,
                surface_step=surface_step,
                daylight=daylight,
            )
        )
