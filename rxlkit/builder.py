"""Build Trimble RoadXML (.rxl) corridor files from PIs, PVIs, templates, reference lines, and slope tables."""
import copy
import csv
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from .stations import parse_sta


def _pi_elements(pis, start_station=0.0):
    """Convert [(north, east, radius_or_None), ...] into Straight and Arc element dicts."""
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
        _, az_in = legs[i - 1]
        _, az_out = legs[i]
        delta = (az_out - az_in + math.pi) % (2.0 * math.pi) - math.pi
        theta = abs(delta)
        if theta < 1e-9:
            continue
        t_len = r * math.tan(theta / 2.0)
        arc_len = r * theta
        ni, ei, _ = pts[i]
        pc = (ni - t_len * math.cos(az_in), ei - t_len * math.sin(az_in))
        pt = (ni + t_len * math.cos(az_out), ei + t_len * math.sin(az_out))
        direction = "Right" if delta > 0 else "Left"
        curves[i] = dict(r=float(r), t=t_len, length=arc_len, pc=pc, pt=pt, az_in=az_in, direction=direction)

    elements = []
    sta = float(start_station)
    for i, (d, az) in enumerate(legs):
        c_prev = curves[i]
        c_next = curves[i + 1]
        t_prev = c_prev["t"] if c_prev else 0.0
        t_next = c_next["t"] if c_next else 0.0
        straight_len = d - t_prev - t_next
        if straight_len < -1e-6:
            raise ValueError(f"curve tangents overlap on leg {i + 1} (need {t_prev + t_next:.3f} m, leg is {d:.3f} m)")
        p_start = c_prev["pt"] if c_prev else (pts[i][0], pts[i][1])
        p_end = c_next["pc"] if c_next else (pts[i + 1][0], pts[i + 1][1])
        if straight_len > 1e-6:
            elements.append(dict(
                tag="Straight", start_station=sta, start_az=math.degrees(az),
                start=p_start, end=p_end, length=straight_len,
            ))
            sta += straight_len
        if c_next:
            elements.append(dict(
                tag="Arc", start_station=sta, start_az=math.degrees(c_next["az_in"]),
                start=c_next["pc"], end=c_next["pt"], length=c_next["length"],
                direction=c_next["direction"], radius=c_next["r"],
            ))
            sta += c_next["length"]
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


def build_rxl(spec, *, ref_lines=None, ref_step=None, daylight=None):
    """Build a Trimble RoadXML 6.4 string from a corridor spec dict.

    Optional pre-processors:
      - ``ref_lines``: dict of ``name -> PlanFeature | [(N, E[, Z]), ...]`` for ``"ref"`` nodes.
      - ``daylight``: dict of kwargs passed to ``resolve_daylight(spec, **daylight)`` for
        ``"sideslope": True`` template segments (must include ``target_surface``).
    """
    if ref_lines:
        spec = resolve_reference_lines(spec, ref_lines, step=ref_step)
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
        else:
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
            if "slope" in seg or "ratio" in seg:
                h = float(seg["h"])
                if "slope" in seg:
                    slope_pct = float(seg["slope"])
                else:
                    ratio = float(seg["ratio"])
                    if abs(ratio) < 1e-12:
                        raise ValueError(f"ratio cannot be zero in template {tname}")
                    slope_pct = 100.0 / ratio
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


def write_rxl(path, spec, *, ref_lines=None, ref_step=None, daylight=None):
    """Write a Trimble RoadXML (.rxl) file from a corridor spec dict."""
    with open(path, 'w', encoding='utf-8', newline='\r\n') as fh:
        fh.write(build_rxl(spec, ref_lines=ref_lines, ref_step=ref_step, daylight=daylight))
