"""Command line: python -m rxlkit <command> ...  (see README.md)"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np

from . import builder, earthwork, junctions, landxml, reports, surfaces, tin
from .roadxml import Corridor


def _out(path):
    return sys.stdout if path in (None, "-") else open(path, "w", encoding="utf-8")


def _is_landxml(path):
    return os.path.splitext(path)[1].lower() == ".xml"


def _landxml_centreline(path, name):
    """(alignment, profile) from a LandXML file; the named alignment, or the only one in the file."""
    aln = landxml.read_alignment(path, name)
    return aln, aln.profile


def _print_vpis(profile, o):
    print(f"VPIs ({profile.name}):" if getattr(profile, "name", "") else "VPIs:", file=o)
    for s, z, g in profile.grades():
        print(f"  {s:>12.4f}  {z:>9.4f}" + ("" if g is None else f"  grade in {100 * g:+.4f}%"), file=o)


def cmd_info(a):
    o = _out(a.out)
    if _is_landxml(a.rxl):
        aln, prof = _landxml_centreline(a.rxl, a.alignment)
        print(f"alignment: {aln.name}  {aln.start:.3f} to {aln.end:.3f}", file=o)
        for el in aln.elements:
            ks = (el["k0"],) if el["k0"] == el["k1"] else (el["k0"], el["k1"])
            r = "" if not any(ks) else "  R " + " to ".join("inf" if k == 0 else f"{1 / abs(k):.3f}" for k in ks)
            print(f"  {el['tag']:<7} from {el['s0']:>11.3f}  length {el['L']:>9.3f}{r}", file=o)
        if prof is None:
            print("no design profile (<ProfAlign>) in the file", file=o)
        else:
            _print_vpis(prof, o)
            if len(aln.profiles) > 1:
                print("other profiles (not used): " + ", ".join(p.name for p in aln.profiles[1:]), file=o)
        return
    c = Corridor.load(a.rxl)
    if getattr(a, "report", None):
        reports.write_definition_report(c, a.report, sta_group=getattr(a, "sta_group", 1000))
        print(f"wrote definition report: {a.report}")
        return
    al = c.alignment
    print(f"corridor: {c.name}", file=o)
    print(f"alignment {al.start:.3f} to {al.end:.3f}; element ends, integrated vs file:", file=o)
    for tag, s0, dn, de in al.closure():
        print(f"  {tag:<11} from {s0:>11.3f}  dN {dn:+.4f}  dE {de:+.4f}", file=o)
    if c.profile:
        _print_vpis(c.profile, o)
    print("templates (offset, elevation of each breakpoint, outward):", file=o)
    for s, L, R in c.templates.positions:
        if L is None:
            print(f"  {s:>11.4f}  (no template)", file=o)
            continue
        z = c.profile.elevation(s)
        side = lambda k: "  ".join(f"{abs(off):.3f}@{pz:.3f}" for off, pz in c.side(s, k))
        print(f"  {s:>11.4f}  CL {z:8.3f} | L {side('L')} | R {side('R')}", file=o)
    if c.steps():
        print("template pairs < 5 cm apart (steps/corners): "
              + ", ".join(f"{x:.4f}/{y:.4f}" for x, y in c.steps()), file=o)


def cmd_points(a):
    """Station/offset of points from a P,N,E[,Z] CSV; with Z, also the difference from the profile."""
    if _is_landxml(a.rxl):
        aln, prof = _landxml_centreline(a.rxl, a.alignment)
    else:
        c = Corridor.load(a.rxl)
        aln, prof = c.alignment, c.profile
    o = _out(a.out)
    rows = [r for r in csv.reader(open(a.csv, newline="", encoding="utf-8-sig")) if r and not r[0].startswith("#")]
    print(f"{'point':<10} {'station':>11} {'offset':>9} {'Z':>9} {'profile':>9} {'dZ':>8}", file=o)
    for r in rows:
        try:
            n, e = float(r[1]), float(r[2])
        except ValueError:
            continue  # header
        s, off = aln.station_offset(n, e)
        line = f"{r[0]:<10} {s:>11.3f} {off:>+9.3f}"
        if len(r) > 3 and r[3].strip() and prof is not None and prof.start <= s <= prof.end:
            z, zp = float(r[3]), prof.elevation(s)
            line += f" {z:>9.3f} {zp:>9.3f} {z - zp:>+8.3f}"
        print(line, file=o)


def cmd_walls(a):
    c = Corridor.load(a.rxl)
    os.makedirs(a.out_dir, exist_ok=True)
    for side, label in (("L", a.left_label), ("R", a.right_label)):
        name = f"{a.prefix} - {label}" if a.prefix else label
        s = surfaces.wall_surface(c, side, step=a.step, name=name,
                                  desc=f"{label} of {c.name}, toe to top, from RXL templates")
        feats = [] if a.no_linework else surfaces.wall_features(c, side, step=a.step, layer=f"{name} LINEWORK")
        path = os.path.join(a.out_dir, f"{name}.xml")
        landxml.write_surfaces(path, [s], "rxlkit", f"From {c.name}", features=feats, project_name=name)
        if a.dxf:
            dxf_feats = feats or surfaces.wall_features(c, side, step=a.step, layer=f"{name} LINEWORK")
            landxml.write_dxf_features(os.path.join(a.out_dir, f"{name}.dxf"), dxf_feats)
        _report(path, s, len(feats))


def cmd_channel(a):
    c = Corridor.load(a.rxl)
    name = a.name or os.path.splitext(os.path.basename(a.out))[0]
    s = surfaces.channel_surface(c, step=a.step, name=name, desc=f"Full cross-section of {c.name}, from RXL templates")
    feats = [] if a.no_linework else surfaces.corridor_features(c, step=a.step, layer=f"{name} LINEWORK")
    landxml.write_surfaces(a.out, [s], "rxlkit", f"From {c.name}", features=feats, project_name=name)
    if a.dxf is not None:
        dxf_path = a.dxf or (os.path.splitext(a.out)[0] + ".dxf")
        dxf_feats = feats or surfaces.corridor_features(c, step=a.step, layer=f"{name} LINEWORK")
        landxml.write_dxf_features(dxf_path, dxf_feats)
        print(f"{dxf_path}: {len(dxf_feats)} 3D polylines")
    _report(a.out, s, len(feats))


def cmd_layers(a):
    c = Corridor.load(a.rxl)
    layer_defs = []
    for spec in a.layer:
        if ":" not in spec:
            raise ValueError(f"--layer expects NAME:DEPTH_M, got {spec!r}")
        lname, dtxt = spec.split(":", 1)
        layer_defs.append((lname.strip(), float(dtxt)))
    prefix = f"{a.prefix}-" if a.prefix else f"{c.name}-"
    built = junctions.structure_layer_surfaces(
        c,
        layer_defs,
        step=a.step,
        foreslope_h_per_v=a.foreslope,
        eop_index=a.eop_index,
        prefix=prefix,
    )
    os.makedirs(a.out_dir, exist_ok=True)
    if a.combined:
        all_surfs = [s for s, _ in built]
        all_feats = [] if a.no_linework else [f for _, fs in built for f in fs]
        xml_path = os.path.join(a.out_dir, f"{prefix}LAYERS.xml")
        landxml.write_surfaces(xml_path, all_surfs, "rxlkit", f"Layers from {c.name}", features=all_feats, project_name=c.name)
        for s, fs in built:
            _report(xml_path, s, 0 if a.no_linework else len(fs))
        if a.dxf:
            dxf_feats = [f for _, fs in built for f in fs]
            dxf_path = os.path.join(a.out_dir, f"{prefix}LAYERS.dxf")
            landxml.write_dxf_features(dxf_path, dxf_feats)
            print(f"{dxf_path}: {len(dxf_feats)} 3D polylines")
        return
    for s, fs in built:
        feats = [] if a.no_linework else fs
        xml_path = os.path.join(a.out_dir, f"{s.name}.xml")
        landxml.write_surfaces(xml_path, [s], "rxlkit", f"Layer from {c.name}", features=feats, project_name=s.name)
        _report(xml_path, s, len(feats))
        if a.dxf:
            dxf_path = os.path.join(a.out_dir, f"{s.name}.dxf")
            landxml.write_dxf_features(dxf_path, fs)
            print(f"{dxf_path}: {len(fs)} 3D polylines")


def cmd_soe(a):
    c = Corridor.load(a.rxl)
    sides = ("CL",) if a.cl_only else ("CL", "L", "R")
    codes = None if not a.codes else [x.strip() for x in a.codes.split(",") if x.strip()]
    step = None if a.key_only else a.step
    rows = reports.soe_rows(c, step=step, include_key=True, sides=sides, codes=codes, sta_group=a.sta_group)
    if a.out:
        reports.write_soe_csv(a.out, rows)
        print(f"{a.out}: {len(rows)} SOE rows")
    else:
        print(f"{'Station':>10}  {'Labels':<14}  {'Side':<4}  {'Code':<12}  {'Offset':>8}  {'North':>12}  {'East':>12}  {'Elev':>9}")
        for r in rows:
            print(
                f"{r['station_fmt']:>10}  {r['labels']:<14}  {r['side']:<4}  {r['code']:<12}  "
                f"{r['offset']:+8.3f}  {r['north']:12.3f}  {r['east']:12.3f}  {r['elevation']:9.3f}"
            )


def cmd_earthwork(a):
    c = Corridor.load(a.rxl)
    og = landxml.read_surface(a.ground)
    strata = []
    for spec in (a.strata or []):
        if ":" not in spec:
            raise ValueError(f"--strata expects NAME:PATH.xml, got {spec!r}")
        sname, spath = spec.split(":", 1)
        strata.append((sname.strip(), landxml.read_surface(spath.strip())))
    res = earthwork.corridor_earthwork(
        c,
        og,
        step=a.step,
        offset_step=a.offset_step,
        strata=strata or None,
        cut_factor=a.cut_factor,
        fill_factor=a.fill_factor,
        curve_adjust=not a.no_curve_adjust,
        start_station=a.start,
        end_station=a.end,
        sta_group=a.sta_group,
    )
    t = res["totals"]
    print(f"{c.name}: Cut {t['cut_vol']:.2f} m3 (adj {t['cut_adj']:.2f}) | "
          f"Fill {t['fill_vol']:.2f} m3 (adj {t['fill_adj']:.2f}) | Net {t['net_vol']:+.2f} m3"
          + (" [curve-adjusted]" if t["curve_adjusted"] else " [unadjusted]"))
    for sname, svol in t["strata_vols"].items():
        print(f"  stratum {sname}: {svol:.2f} m3")
    if a.out:
        earthwork.write_earthwork_csv(a.out, res)
        print(f"wrote {a.out}: {len(res['stations'])} stations")


def cmd_batter(a):
    c = Corridor.load(a.rxl)
    pts = []
    with open(a.csv, "r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.reader(fh):
            if not row or row[0].strip().startswith("#"):
                continue
            try:
                pts.append((row[0].strip(), float(row[1]), float(row[2]), float(row[3])))
            except (ValueError, IndexError):
                continue
    res = reports.batter_conformance(
        c,
        pts,
        side=a.side,
        base_tol=a.base_tol,
        height_rate=a.height_rate,
        max_tol=a.max_tol,
        ref_mode=a.ref,
        start_station=a.start,
        end_station=a.end,
        sta_group=a.sta_group,
    )
    s = res["summary"]
    print(f"{c.name} ({s['side']} batter, ref={s['ref_mode']}): "
          f"{s['passed']}/{s['total']} PASS ({s['pass_pct']:.1f}%), {s['failed']} FAIL | "
          f"max |perp| {s['max_abs_perp']*1000:.1f} mm, RMS {s['rms_perp']*1000:.1f} mm")
    if a.out:
        reports.write_batter_csv(a.out, res)
        print(f"wrote {a.out}: {len(res['rows'])} points")
    return 1 if s["failed"] else 0


def _report(path, s, n_features=0):
    q = tin.quality(s.points, s.faces)
    extra = f", {n_features} breaklines" if n_features else ""
    print(f"{path}: {q['points']} points, {q['faces']} faces{extra}; " +
          ("TIN checks pass" if tin.quality_ok(q) else f"TIN CHECKS FAIL {q}"))


def cmd_check(a):
    bad = False
    for s in landxml.read_surfaces(a.xml):
        q = tin.quality(s.points, s.faces)
        ok = tin.quality_ok(q)
        bad |= not ok
        print(f"{s.name}: {q['points']} points, {q['faces']} faces | winding +{q['ccw']}/-{q['cw']} | "
              f"min plan area {q['min_plan_area'] * 1e4:.2f} cm2 | duplicate XY {q['duplicate_xy']} | "
              f"edges on >2 faces {q['nonmanifold_edges']} | {'OK' if ok else 'PROBLEM'}")
    return 1 if bad else 0


def _design_crossing(c, sta, side, dz):
    """Offset (positive) where the template polyline on `side` first rises dz above the CL elevation."""
    z0 = c.profile.elevation(sta)
    prev = (0.0, z0)
    for off, z in c.side(sta, side):
        if z - z0 >= dz:
            (o1, z1), (o2, z2) = prev, (abs(off), z)
            return o1 + (o2 - o1) * (z0 + dz - z1) / (z2 - z1)
        prev = (abs(off), z)
    return None


def cmd_compare(a):
    """Any TIN vs the corridor: CL elevation and the offset where each side reaches given heights above CL."""
    c = Corridor.load(a.rxl)
    s = landxml.read_surface(a.xml, a.surface)
    o = _out(a.out)
    S, offs, Z = tin.raster_station_offset(s.points, s.faces, c.alignment, ds=a.step, do=a.resolution)
    jc = int(np.argmin(np.abs(offs)))
    heights = [float(h) for h in a.heights.split(",")]
    first, last = c.extent
    print(f"surface '{s.name}': {len(s.points)} points, {len(s.faces)} visible faces, Z "
          f"{s.points[:, 2].min():.3f}..{s.points[:, 2].max():.3f}", file=o)
    covered = S[~np.isnan(Z[:, jc])]
    if len(covered):
        print(f"covers the centreline from {covered.min():.1f} to {covered.max():.1f} "
              f"(corridor {first:.2f} to {last:.2f}); raster {a.step} m x {a.resolution} m, so offsets are "
              f"+/- {a.resolution} m", file=o)
    print("offset differences are surface minus design (+ = surface wider); '--' = surface does not reach", file=o)
    print(f"{'station':>9} {'CL dZ':>7} | " + " | ".join(f"h{h:g}: L / R" for h in heights), file=o)

    def crossing(row, sgn, zlim):
        rng = range(jc, len(offs)) if sgn > 0 else range(jc, -1, -1)
        for j in rng:
            if np.isnan(row[j]):
                return None
            if row[j] > zlim:
                return abs(offs[j])
        return None

    fm = lambda x: "   -- " if x is None else f"{x:+6.2f}"
    for i, sta in enumerate(S):
        if not (first <= sta <= last) or np.isnan(Z[i, jc]) or abs(sta / a.every - round(sta / a.every)) > 1e-6:
            continue
        zc = c.profile.elevation(sta)
        cells = []
        for h in heights:
            pair = []
            for sgn, side in ((-1, "L"), (1, "R")):
                d = _design_crossing(c, sta, side, h)
                t = crossing(Z[i], sgn, zc + h)
                pair.append(fm(None if d is None or t is None else t - d))
            cells.append(" / ".join(pair))
        print(f"{sta:>9.2f} {Z[i, jc] - zc:>+7.3f} | " + " | ".join(cells), file=o)


def cmd_build(a):
    """Build an RXL corridor file from a JSON spec (horizontal PIs, vertical PVIs, templates)."""
    with open(a.spec, encoding="utf-8") as fh:
        spec = json.load(fh)
    builder.write_rxl(a.out, spec)
    c = Corridor.load(a.out)
    worst = max((math.hypot(dn, de) for _, _, dn, de in c.alignment.closure()), default=0.0)
    print(f"{a.out}: {c.name}, alignment {c.alignment.start:.3f}..{c.alignment.end:.3f} m, max closure {worst * 1000:.3f} mm")


def cmd_verify(a):
    """Exact checks of a TIN built from the corridor: points on every template segment must lie on the surface,
    once. Misses on steep segments are reported as horizontal distance, on flat ones as elevation."""
    c = Corridor.load(a.rxl)
    s = landxml.read_surface(a.xml, a.surface)
    P, F = s.points, s.faces
    first, last = c.extent
    lo, hi = a.start if a.start is not None else first, a.end if a.end is not None else last
    worst, worst_at, miss, overlap, n = 0.0, None, 0, 0, 0
    for sta in np.arange(lo, hi, a.every) + a.every * 0.37:
        if sta > hi:
            break
        z0 = c.profile.elevation(sta)
        for side in ("L", "R"):
            prev = (0.0, z0)
            for off, z in c.side(sta, side):
                for t in (0.05, 0.5, 0.95):
                    po, pz = prev[0] + (off - prev[0]) * t, prev[1] + (z - prev[1]) * t
                    zs = tin.elevations_at(P, F, *c.alignment.point(sta, po))
                    n += 1
                    if len(zs) == 0:
                        miss += 1
                        continue
                    if zs.max() - zs.min() > 0.001:
                        overlap += 1
                    dh, dv = abs(off - prev[0]), abs(z - prev[1])
                    err = abs(zs[0] - pz) * (dh / dv if dv > dh else 1.0)
                    if err > worst:
                        worst, worst_at = err, (round(float(sta), 2), side, round(float(po), 3))
                prev = (off, z)
    print(f"{n} points on template segments, {lo:.2f} to {hi:.2f} every {a.every} m: worst miss "
          f"{worst * 1000:.1f} mm at {worst_at} (station, side, offset); off surface {miss}; overlapping {overlap}")
    return 1 if miss or overlap or worst > a.tolerance else 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="rxlkit", description="Trimble RoadXML corridor tools")
    sub = p.add_subparsers(dest="cmd", required=True)

    aln_help = "alignment name in a LandXML file with several"
    q = sub.add_parser("info", help="alignment closure, VPIs and templates of an RXL (or alignment + VPIs of a "
                       "LandXML .xml)")
    q.add_argument("rxl"); q.add_argument("-o", "--out"); q.add_argument("--alignment", help=aln_help)
    q.add_argument("--report", help="write formatted Corridor Definition Report (.md, .txt, .json, or .xlsx)")
    q.add_argument("--sta-group", type=int, default=1000, help="station grouping for --report (default 1000)")
    q.set_defaults(fn=cmd_info)

    q = sub.add_parser("points", help="station/offset (and dZ to profile) of points in a P,N,E[,Z] CSV, "
                       "against an RXL or a LandXML alignment")
    q.add_argument("rxl"); q.add_argument("csv"); q.add_argument("-o", "--out")
    q.add_argument("--alignment", help=aln_help)
    q.set_defaults(fn=cmd_points)

    q = sub.add_parser("walls", help="separate left and right wall TINs (LandXML, with breakline linework)")
    q.add_argument("rxl"); q.add_argument("out_dir")
    q.add_argument("--prefix", default="", help="surface/file name prefix")
    q.add_argument("--left-label", default="LEFT WALL"); q.add_argument("--right-label", default="RIGHT WALL")
    q.add_argument("--step", type=float, default=0.5, help="sample spacing between templates (m)")
    q.add_argument("--no-linework", action="store_true", help="omit embedded breaklines and PlanFeatures")
    q.add_argument("--dxf", action="store_true", help="also write companion 3D DXF linework next to each XML")
    q.set_defaults(fn=cmd_walls)

    q = sub.add_parser("channel", help="one TIN of the whole cross-section (LandXML, with breakline linework)")
    q.add_argument("rxl"); q.add_argument("out"); q.add_argument("--name")
    q.add_argument("--step", type=float, default=0.5, help="sample spacing between templates (m)")
    q.add_argument("--no-linework", action="store_true", help="omit embedded breaklines and PlanFeatures")
    q.add_argument("--dxf", nargs="?", const="", default=None,
                   help="also write 3D DXF linework (default: same path as out with .dxf)")
    q.set_defaults(fn=cmd_channel)

    q = sub.add_parser("check", help="TIN validity checks for every surface in a LandXML file")
    q.add_argument("xml")
    q.set_defaults(fn=cmd_check)

    q = sub.add_parser("compare", help="compare any TIN with the corridor (coverage, CL, wall offsets)")
    q.add_argument("rxl"); q.add_argument("xml"); q.add_argument("--surface", help="surface name if several")
    q.add_argument("--heights", default="0.1,1,5,10,20", help="heights above CL to compare offsets at")
    q.add_argument("--every", type=float, default=2.0); q.add_argument("--step", type=float, default=0.5)
    q.add_argument("--resolution", type=float, default=0.05, help="offset raster cell (m)")
    q.add_argument("-o", "--out")
    q.set_defaults(fn=cmd_compare)

    q = sub.add_parser("verify", help="exact check that a TIN built from the corridor matches its templates")
    q.add_argument("rxl"); q.add_argument("xml"); q.add_argument("--surface")
    q.add_argument("--every", type=float, default=1.0); q.add_argument("--start", type=float)
    q.add_argument("--end", type=float); q.add_argument("--tolerance", type=float, default=0.025)
    q.set_defaults(fn=cmd_verify)

    q = sub.add_parser("build", help="build an RXL corridor from a JSON spec")
    q.add_argument("spec"); q.add_argument("out")
    q.set_defaults(fn=cmd_build)

    q = sub.add_parser("layers", help="build subgrade / road-structure LandXML TINs and breaklines")
    q.add_argument("rxl"); q.add_argument("out_dir")
    q.add_argument("--layer", action="append", required=True, help="NAME:DEPTH_M below FG (repeatable, e.g. BASE:0.15)")
    q.add_argument("--prefix", default="", help="surface/file name prefix (default: corridor name)")
    q.add_argument("--step", type=float, default=2.0, help="sample spacing between templates (m)")
    q.add_argument("--foreslope", type=float, default=2.0, help="foreslope H:1V for layer widening (default 2.0)")
    q.add_argument("--eop-index", type=int, default=0, help="0-based template node index of EOP (default 0)")
    q.add_argument("--no-linework", action="store_true", help="omit embedded breaklines and PlanFeatures")
    q.add_argument("--dxf", action="store_true", help="also write companion 3D DXF linework")
    q.add_argument("--combined", action="store_true", help="write all layer surfaces into one LandXML file")
    q.set_defaults(fn=cmd_layers)

    q = sub.add_parser("soe", help="Station/Offset/Elevation report at key and even stations")
    q.add_argument("rxl")
    q.add_argument("-o", "--out", help="output CSV path (default: print table to stdout)")
    q.add_argument("--step", type=float, default=10.0, help="even-station spacing in m (default 10.0)")
    q.add_argument("--key-only", action="store_true", help="report key HAL/VAL/template/SE stations only")
    q.add_argument("--cl-only", action="store_true", help="report centerline only")
    q.add_argument("--codes", help="comma-separated node code filter (e.g. CL,EOP)")
    q.add_argument("--sta-group", type=int, default=1000, help="station grouping (1000 for 1+000, 100 for 10+00)")
    q.set_defaults(fn=cmd_soe)

    q = sub.add_parser("earthwork", help="curve-adjusted corridor AEA earthwork & strata volumes")
    q.add_argument("rxl"); q.add_argument("ground", help="original ground LandXML surface")
    q.add_argument("-o", "--out", help="optional station-by-station CSV output path")
    q.add_argument("--step", type=float, default=2.0, help="station interval (m, default 2.0)")
    q.add_argument("--offset-step", type=float, default=0.25, help="cross-section offset sampling step (m)")
    q.add_argument("--strata", action="append", help="stratum NAME:PATH.xml ordered top-to-bottom (repeatable)")
    q.add_argument("--cut-factor", type=float, default=1.0, help="cut bulkage/swell factor (default 1.0)")
    q.add_argument("--fill-factor", type=float, default=1.0, help="fill shrinkage/compaction factor (default 1.0)")
    q.add_argument("--no-curve-adjust", action="store_true", help="disable Pappus centroid curve adjustment")
    q.add_argument("--start", type=float); q.add_argument("--end", type=float)
    q.add_argument("--sta-group", type=int, default=1000)
    q.set_defaults(fn=cmd_earthwork)

    q = sub.add_parser("batter", help="height-dependent batter/slope conformance QC from P,N,E,Z CSV")
    q.add_argument("rxl"); q.add_argument("csv", help="surveyed slope points CSV (ID,N,E,Z)")
    q.add_argument("--side", default="L", help="corridor side: L or R (default L)")
    q.add_argument("--base-tol", type=float, default=0.05, help="base perpendicular tolerance in m (default 0.05)")
    q.add_argument("--height-rate", type=float, default=0.02, help="extra tolerance per m of height (default 0.02)")
    q.add_argument("--max-tol", type=float, default=None, help="optional maximum tolerance cap in m")
    q.add_argument("--ref", default="toe", choices=("toe", "top", "cl"), help="height reference line (default toe)")
    q.add_argument("--start", type=float); q.add_argument("--end", type=float)
    q.add_argument("--sta-group", type=int, default=1000)
    q.add_argument("-o", "--out", help="optional per-point CSV output path")
    q.set_defaults(fn=cmd_batter)

    a = p.parse_args(argv)
    return a.fn(a) or 0


if __name__ == "__main__":
    sys.exit(main())
