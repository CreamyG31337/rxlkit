"""Corridor junction & road-structure helpers: RXL trimming, curved TIN clipping, and layer breaklines."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from .landxml import PlanFeature, Surface


def trim_rxl(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    start_station: float | None = None,
    end_station: float | None = None,
    pad: float = 0.01,
) -> tuple[int, int, int]:
    """Trim an existing Trimble RoadXML (.rxl) corridor to [start_station, end_station].

    Inserts clean ``<Type>None</Type>`` boundary markers at ``start_station - pad`` and
    ``end_station + pad`` (when those bounds are given) and prunes unused
    ``<TemplateRecord>`` definitions.

    Returns ``(dropped_before, dropped_after, kept_count)``.
    """
    tree = ET.parse(src_path)
    root = tree.getroot()
    tp = root.find("TemplatePositioning")
    if tp is None:
        raise ValueError("RXL file has no <TemplatePositioning> element")

    applies = list(tp.findall("ApplyTemplates"))
    dropped_before = 0
    dropped_after = 0
    kept = []

    def _none_marker(sta: float) -> ET.Element:
        el = ET.Element("ApplyTemplates")
        ET.SubElement(el, "Station").text = f"{sta:.8f}"
        for side_tag in ("LeftSide", "RightSide"):
            s_el = ET.SubElement(el, side_tag)
            ET.SubElement(s_el, "Type").text = "None"
        return el

    if start_station is not None:
        kept.append(_none_marker(start_station - pad))

    for a in applies:
        st_txt = a.findtext("Station")
        if st_txt is None:
            continue
        st = float(st_txt)
        if start_station is not None and st < start_station - 1e-6:
            dropped_before += 1
            continue
        if end_station is not None and st > end_station + 1e-6:
            dropped_after += 1
            continue
        kept.append(a)

    if end_station is not None:
        kept.append(_none_marker(end_station + pad))

    tp.clear()
    for a in kept:
        tp.append(a)

    used_names: set[str] = set()
    for a in tp.findall("ApplyTemplates"):
        for side_tag in ("LeftSide", "RightSide"):
            s_el = a.find(side_tag)
            if s_el is not None and s_el.findtext("Type") == "UserDefined":
                name = s_el.findtext("Name")
                if name:
                    used_names.add(name)

    for t_el in list(root.findall("TemplateRecord")):
        if t_el.findtext("Name") not in used_names:
            root.remove(t_el)

    ET.indent(tree, space="  ")
    Path(dst_path).parent.mkdir(parents=True, exist_ok=True)
    tree.write(dst_path, encoding="utf-8", xml_declaration=True)

    kept_defined = sum(
        1
        for a in kept
        if any(
            (s := a.find(tag)) is not None and s.findtext("Type") == "UserDefined"
            for tag in ("LeftSide", "RightSide")
        )
    )
    return dropped_before, dropped_after, kept_defined


def _subdivide_long_edges(
    pts: np.ndarray,
    faces: np.ndarray,
    near_mask: np.ndarray,
    max_edge: float,
    max_passes: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Iteratively split the longest edge (> max_edge) of marked triangles so curved
    boundaries cannot slice through the middle of a long straight chord edge."""
    pt_list = list(pts)
    face_list = [tuple(int(x) for x in f) for f in faces]
    active = list(near_mask)

    for _ in range(max_passes):
        edge_mid: dict[tuple[int, int], int] = {}
        next_faces: list[tuple[int, int, int]] = []
        next_active: list[bool] = []
        changed = False

        for (a, b, c), is_near in zip(face_list, active):
            if not is_near:
                next_faces.append((a, b, c))
                next_active.append(False)
                continue
            pa, pb, pc = pt_list[a], pt_list[b], pt_list[c]
            d_ab = math.hypot(pb[0] - pa[0], pb[1] - pa[1])
            d_bc = math.hypot(pc[0] - pb[0], pc[1] - pb[1])
            d_ca = math.hypot(pa[0] - pc[0], pa[1] - pc[1])
            longest = max(d_ab, d_bc, d_ca)
            if longest <= max_edge:
                next_faces.append((a, b, c))
                next_active.append(True)
                continue

            changed = True
            if d_ab >= d_bc and d_ab >= d_ca:
                u, v, opp = a, b, c
            elif d_bc >= d_ca:
                u, v, opp = b, c, a
            else:
                u, v, opp = c, a, b

            key = (min(u, v), max(u, v))
            if key not in edge_mid:
                edge_mid[key] = len(pt_list)
                pt_list.append(0.5 * (pt_list[u] + pt_list[v]))
            m = edge_mid[key]
            # Preserve winding order
            if (u, v, opp) == (a, b, c):
                next_faces.extend([(a, m, c), (m, b, c)])
            elif (u, v, opp) == (b, c, a):
                next_faces.extend([(b, m, a), (m, c, a)])
            else:
                next_faces.extend([(c, m, b), (m, a, b)])
            next_active.extend([True, True])

        face_list = next_faces
        active = next_active
        if not changed:
            break

    return np.asarray(pt_list, dtype=float), np.asarray(face_list, dtype=int)


def clip_tin_outside_alignment(
    surface: Surface,
    alignment,
    *,
    offset: float,
    side: str = "left",
    sta_range: tuple[float, float] | None = None,
    max_edge: float = 1.0,
    tol: float = 1e-4,
) -> tuple[Surface, int, int]:
    """Clip a LandXML TIN surface along a curved alignment offset boundary (pure NumPy).

    - ``side="left"`` keeps the region outside ``offset`` on the left (``al_offset <= offset``)
      and discards triangles extending inside (``al_offset > offset``).
    - ``side="right"`` keeps the region outside ``offset`` on the right (``al_offset >= offset``)
      and discards triangles extending inside (``al_offset < offset``).

    Long triangle edges near the boundary are subdivided to ``<= max_edge`` first so a long
    straight chord edge cannot bridge across a convex alignment curve. Crossing edges are
    split by exact bisection on ``alignment.station_offset`` with linear Z interpolation.

    Returns ``(clipped_surface, dropped_triangles, split_triangles)``.
    """
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    sign = 1.0 if side == "left" else -1.0  # signed f > 0 means inside (discard)

    pts = np.asarray(surface.points, dtype=float)
    faces = np.asarray(surface.faces, dtype=int)
    if len(faces) == 0:
        return Surface(name=surface.name, points=pts, faces=faces), 0, 0

    # Identify triangles near the clipping station range (if given)
    if sta_range is not None:
        s_lo, s_hi = float(sta_range[0]), float(sta_range[1])
        s_samples = np.linspace(s_lo, s_hi, max(2, int(math.ceil((s_hi - s_lo) / 2.0)) + 1))
        ref_ne = np.array([alignment.point(s, offset) for s in s_samples])
        nmin, nmax = ref_ne[:, 0].min() - 25.0, ref_ne[:, 0].max() + 25.0
        emin, emax = ref_ne[:, 1].min() - 25.0, ref_ne[:, 1].max() + 25.0
        cent_n = pts[faces, 0].mean(axis=1)
        cent_e = pts[faces, 1].mean(axis=1)
        near_face = (cent_n >= nmin) & (cent_n <= nmax) & (cent_e >= emin) & (cent_e <= emax)
    else:
        s_lo, s_hi = -1e18, 1e18
        near_face = np.ones(len(faces), dtype=bool)

    if max_edge > 0:
        pts, faces = _subdivide_long_edges(pts, faces, near_face, max_edge=max_edge)

    # Evaluate signed distance to boundary for vertices near sta_range
    fval = np.full(len(pts), -10.0, dtype=float)
    if sta_range is not None:
        v_near = (pts[:, 0] >= nmin) & (pts[:, 0] <= nmax) & (pts[:, 1] >= emin) & (pts[:, 1] <= emax)
    else:
        v_near = np.ones(len(pts), dtype=bool)

    for i in np.where(v_near)[0]:
        ss, so = alignment.station_offset(float(pts[i, 0]), float(pts[i, 1]))
        if s_lo <= ss <= s_hi:
            fval[i] = sign * (so - offset)

    new_pts = list(pts)
    edge_cache: dict[tuple[int, int], int] = {}

    def _cross_pt(i0: int, i1: int) -> int:
        key = (min(i0, i1), max(i0, i1))
        if key in edge_cache:
            return edge_cache[key]
        p0, p1 = pts[i0], pts[i1]
        if fval[i0] > 0:
            p0, p1 = p1, p0
        lo, hi = 0.0, 1.0
        for _ in range(24):
            mid = 0.5 * (lo + hi)
            pm = p0 + mid * (p1 - p0)
            _, so = alignment.station_offset(float(pm[0]), float(pm[1]))
            if sign * (so - offset) <= 0.0:
                lo = mid
            else:
                hi = mid
        pm = p0 + lo * (p1 - p0)
        idx = len(new_pts)
        new_pts.append(pm)
        edge_cache[key] = idx
        return idx

    new_faces: list[tuple[int, int, int]] = []
    dropped = 0
    split = 0

    for a, b, c in faces:
        verts = [int(a), int(b), int(c)]
        out_v = [v for v in verts if fval[v] <= tol]
        in_v = [v for v in verts if fval[v] > tol]
        if len(out_v) == 3:
            new_faces.append((verts[0], verts[1], verts[2]))
        elif len(out_v) == 0:
            dropped += 1
        elif len(out_v) == 1:
            split += 1
            v0 = out_v[0]
            k = verts.index(v0)
            v1, v2 = verts[(k + 1) % 3], verts[(k + 2) % 3]
            c1 = _cross_pt(v0, v1)
            c2 = _cross_pt(v0, v2)
            new_faces.append((v0, c1, c2))
        else:  # 2 outside, 1 inside
            split += 1
            vi = in_v[0]
            k = verts.index(vi)
            v1, v2 = verts[(k + 1) % 3], verts[(k + 2) % 3]
            c1 = _cross_pt(vi, v1)
            c2 = _cross_pt(vi, v2)
            new_faces.append((v1, v2, c2))
            new_faces.append((v1, c2, c1))

    if not new_faces:
        return Surface(name=surface.name, points=np.zeros((0, 3)), faces=np.zeros((0, 3), dtype=int)), dropped, split

    nf = np.asarray(new_faces, dtype=int)
    used, inv = np.unique(nf.ravel(), return_inverse=True)
    comp_pts = np.asarray(new_pts, dtype=float)[used]
    comp_faces = inv.reshape(-1, 3)
    return Surface(name=surface.name, points=comp_pts, faces=comp_faces), dropped, split


def _layer_edge_offset(
    side_pts: Sequence[tuple[float, float]],
    eop_index: int,
    depth: float,
    foreslope_h_per_v: float,
) -> tuple[float, float]:
    """Compute outer (abs_offset, elevation) of a road-structure layer at `depth` below EOP.

    Widens outward from EOP by ``foreslope_h_per_v * depth``, or terminates earlier if a rising
    backslope segment in ``side_pts`` crosses the layer elevation before that offset.
    """
    eop_o, eop_z = abs(side_pts[eop_index][0]), side_pts[eop_index][1]
    target_h = eop_o + foreslope_h_per_v * depth
    target_z = eop_z - depth

    for i in range(eop_index, len(side_pts) - 1):
        o0, z0 = abs(side_pts[i][0]), side_pts[i][1]
        o1, z1 = abs(side_pts[i + 1][0]), side_pts[i + 1][1]
        if z0 <= target_z <= z1 and z1 > z0 + 1e-9:
            frac = (target_z - z0) / (z1 - z0)
            hit_h = o0 + frac * (o1 - o0)
            if hit_h < target_h:
                return hit_h, target_z
    return target_h, target_z


def _sample_stations(corridor, step: float) -> list[float]:
    """Sample stations across corridor.extent at regular `step` plus template stations,
    merging any pair closer than 5 mm so TIN faces never have duplicate XY vertices."""
    s0, s1 = corridor.extent
    raw = list(np.arange(s0, s1 + 1e-9, step))
    if not raw or abs(raw[-1] - s1) > 1e-4:
        raw.append(s1)
    for st in getattr(corridor.templates, "stations", []):
        if s0 - 1e-6 <= st <= s1 + 1e-6:
            raw.append(float(st))
    ordered = sorted({round(float(x), 6) for x in raw})
    # Drop stations closer than 5 mm to the previous kept station (always keep last)
    kept: list[float] = []
    for st in ordered:
        if not kept or st - kept[-1] >= 0.005:
            kept.append(st)
    if ordered and kept[-1] != ordered[-1]:
        kept[-1] = ordered[-1]
    return kept


def _layer_column(corridor, st: float, depth: float, foreslope_h_per_v: float, eop_index: int):
    """Return sorted [(signed_offset, z), ...] for a road-structure layer at station `st`,
    or None if the corridor has no template or fewer nodes than `eop_index + 1`."""
    try:
        lt_pts = corridor.side(st, "left")
        rt_pts = corridor.side(st, "right")
    except ValueError:
        return None
    if len(lt_pts) <= eop_index or len(rt_pts) <= eop_index:
        return None

    zc = float(corridor.profile.elevation(st))
    lo, lz = _layer_edge_offset(lt_pts, eop_index, depth, foreslope_h_per_v)
    ro, rz = _layer_edge_offset(rt_pts, eop_index, depth, foreslope_h_per_v)

    # Preserve any inner lane/crown nodes between CL and EOP (shifted down by depth)
    inner_lt = [(-abs(o), z - depth) for o, z in lt_pts[:eop_index] if abs(o) < lo - 1e-4]
    inner_rt = [(+abs(o), z - depth) for o, z in rt_pts[:eop_index] if abs(o) < ro - 1e-4]
    col = [(-lo, lz)] + list(reversed(inner_lt)) + [(0.0, zc - depth)] + inner_rt + [(+ro, rz)]
    return col


def structure_layer_surface(
    corridor,
    name: str,
    depth: float,
    *,
    step: float = 2.0,
    foreslope_h_per_v: float = 2.0,
    eop_index: int = 0,
    desc: str = "",
) -> Surface:
    """Build a checked, alignment-based LandXML TIN ``Surface`` for a road-structure layer
    at ``depth`` metres vertically below finished grade.

    Each station column runs from the left widened edge (``-lo``) through any inner crown/lane
    nodes and CL (``0.0``) to the right widened edge (``+ro``). Adjacent columns are zipped
    with counter-clockwise plan triangles using the shorter 3D diagonal.
    """
    depth_f = float(depth)
    stations = _sample_stations(corridor, step)
    cols: list[tuple[float, list[tuple[float, float]]]] = []
    for st in stations:
        col = _layer_column(corridor, st, depth_f, foreslope_h_per_v, eop_index)
        if col is not None:
            cols.append((st, col))
    if len(cols) < 2:
        raise ValueError(f"need at least 2 valid stations to build layer surface {name!r}")

    pts: list[tuple[float, float, float]] = []
    col_ids: list[list[int]] = []
    for st, col in cols:
        ids_s: list[int] = []
        for off, z in col:
            pts.append(corridor.xyz(st, off, z))
            ids_s.append(len(pts) - 1)
        col_ids.append(ids_s)

    faces: list[tuple[int, int, int]] = []

    def _tri(a: int, b: int, c: int) -> None:
        (na, ea, _), (nb, eb, _), (nc, ec, _) = pts[a], pts[b], pts[c]
        area2 = (eb - ea) * (nc - na) - (nb - na) * (ec - ea)
        if abs(area2) <= 1e-10:
            return
        faces.append((a, b, c) if area2 > 0 else (a, c, b))

    for ca, cb in zip(col_ids, col_ids[1:]):
        i = j = 0
        na_len, nb_len = len(ca) - 1, len(cb) - 1
        while i < na_len or j < nb_len:
            if i == na_len:
                _tri(ca[i], cb[j], cb[j + 1])
                j += 1
            elif j == nb_len:
                _tri(ca[i], cb[j], ca[i + 1])
                i += 1
            elif math.dist(pts[ca[i + 1]], pts[cb[j]]) <= math.dist(pts[ca[i]], pts[cb[j + 1]]):
                _tri(ca[i], cb[j], ca[i + 1])
                i += 1
            else:
                _tri(ca[i], cb[j], cb[j + 1])
                j += 1

    return Surface(
        name=name,
        points=np.asarray(pts, dtype=float),
        faces=np.asarray(faces, dtype=int),
        desc=desc or f"{name} (-{depth_f:.3f} m below FG)",
    )


def structure_layer_features(
    corridor,
    layers: Iterable[tuple[str, float]],
    *,
    step: float = 2.0,
    foreslope_h_per_v: float = 2.0,
    eop_index: int = 0,
    prefix: str = "",
) -> list[PlanFeature]:
    """Build 3D ``PlanFeature`` breaklines (CL, LT, RT) for sub-grade / road-structure layers.

    ``layers`` is a sequence of ``(layer_name, depth_m)`` pairs measured vertically down from
    finished grade (for example ``[("WGB", 0.15), ("SGSB", 0.45), ("SG", 0.80)]``).
    """
    layer_list = [(str(name), float(depth)) for name, depth in layers]
    stations = _sample_stations(corridor, step)

    buckets: dict[str, dict[str, list[tuple[float, float, float]]]] = {
        name: {"CL": [], "LT": [], "RT": []} for name, _ in layer_list
    }

    for st in stations:
        try:
            lt_pts = corridor.side(float(st), "left")
            rt_pts = corridor.side(float(st), "right")
        except ValueError:
            continue
        if len(lt_pts) <= eop_index or len(rt_pts) <= eop_index:
            continue
        zc = float(corridor.profile.elevation(float(st)))
        n_cl, e_cl = corridor.alignment.point(float(st), 0.0)
        for name, depth in layer_list:
            lo, lz = _layer_edge_offset(lt_pts, eop_index, depth, foreslope_h_per_v)
            ro, rz = _layer_edge_offset(rt_pts, eop_index, depth, foreslope_h_per_v)
            nl, el = corridor.alignment.point(float(st), -lo)
            nr, er = corridor.alignment.point(float(st), +ro)
            buckets[name]["CL"].append((n_cl, e_cl, zc - depth))
            buckets[name]["LT"].append((nl, el, lz))
            buckets[name]["RT"].append((nr, er, rz))

    features: list[PlanFeature] = []
    for name, _ in layer_list:
        for tag in ("CL", "LT", "RT"):
            pts = buckets[name][tag]
            if len(pts) >= 2:
                fname = f"{prefix}{name}-{tag}"
                features.append(PlanFeature(name=fname, points=np.asarray(pts, dtype=float)))
    return features


def structure_layer_surfaces(
    corridor,
    layers: Iterable[tuple[str, float]],
    *,
    step: float = 2.0,
    foreslope_h_per_v: float = 2.0,
    eop_index: int = 0,
    prefix: str = "",
) -> list[tuple[Surface, list[PlanFeature]]]:
    """Build checked LandXML TIN ``Surface`` + CL/LT/RT ``PlanFeature`` breaklines for every
    ``(name, depth_m)`` layer in ``layers``.

    Returns ``[(surface, [cl_feat, lt_feat, rt_feat]), ...]``.
    """
    layer_list = [(str(name), float(depth)) for name, depth in layers]
    all_feats = structure_layer_features(
        corridor,
        layer_list,
        step=step,
        foreslope_h_per_v=foreslope_h_per_v,
        eop_index=eop_index,
        prefix=prefix,
    )
    out: list[tuple[Surface, list[PlanFeature]]] = []
    for name, depth in layer_list:
        sname = f"{prefix}{name}"
        surf = structure_layer_surface(
            corridor,
            sname,
            depth,
            step=step,
            foreslope_h_per_v=foreslope_h_per_v,
            eop_index=eop_index,
        )
        lfeats = [f for f in all_feats if f.name.startswith(f"{sname}-")]
        out.append((surf, lfeats))
    return out
