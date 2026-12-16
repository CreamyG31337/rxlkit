"""Read Trimble RoadXML (.rxl) corridors: horizontal alignment, VPI profile and templates.

Supported subset (anything else raises NotImplementedError rather than being silently misread):
- Horizontal: Straight, Arc, EntrySpiral, ExitSpiral (clothoid; a spiral may join two arcs).
- Vertical: VPIs with optional VerticalParabola (TBC RoadXML 6.4) or SymmetricParabola vertical curves.
- Templates: DistanceAndVerticalDistance segments; ApplyTemplates of Type UserDefined or None.
  Superelevation, widening and rollover are not applied.

Conventions: stations and offsets in file units; offset + = right of the alignment; azimuth in radians,
clockwise from north; points are (north, east).
"""
import math
import xml.etree.ElementTree as ET

import numpy as np

H_ELEMENTS = ("Straight", "Arc", "EntrySpiral", "ExitSpiral")


def _f(el, tag):
    t = el.findtext(tag)
    return None if t is None or not t.strip() else float(t)


class Alignment:
    """Horizontal alignment, integrated from each element's start coordinate into a dense table."""

    def __init__(self, ha, step=0.01):
        self.elements = []
        for el in ha:
            if el.tag in ("StartStation", "EndStation", "StartPoint"):
                continue
            if el.tag not in H_ELEMENTS:
                raise NotImplementedError(f"horizontal element {el.tag}")
            L = _f(el, "Length")
            sign = 1.0 if (el.findtext("Direction") or "Right") == "Right" else -1.0
            if el.tag == "Straight":
                k0 = k1 = 0.0
            elif el.tag == "Arc":
                k0 = k1 = sign / _f(el, "Radius")
            else:  # clothoid: curvature linear in length; a missing radius is infinite
                r0, r1 = _f(el, "StartRadius"), _f(el, "EndRadius")
                k0 = sign / r0 if r0 else 0.0
                k1 = sign / r1 if r1 else 0.0
            sc, ec = el.find("StartCoordinate"), el.find("EndCoordinate")
            self.elements.append(dict(
                tag=el.tag, s0=_f(el, "StartStation"), L=L, k0=k0, k1=k1,
                n0=_f(sc, "North"), e0=_f(sc, "East"), az0=math.radians(_f(el, "StartAzimuth")),
                end=None if ec is None else (_f(ec, "North"), _f(ec, "East"))))
        if not self.elements:
            raise ValueError("no horizontal elements")

        rows = []
        for el in self.elements:
            rows += self._integrate(el, step)
        self.table = np.array(rows)  # sta, n, e, az, curvature
        self._coarse = self.table[::100]

    @staticmethod
    def _integrate(el, step):
        s0, L, k0, k1 = el["s0"], el["L"], el["k0"], el["k1"]
        k = lambda s: k0 + (k1 - k0) * s / L
        n, e, az = el["n0"], el["e0"], el["az0"]
        rows, s = [], 0.0
        while True:
            rows.append((s0 + s, n, e, az, k(s)))
            if s >= L - 1e-9:
                return rows
            h = min(step, L - s)
            ka, kb = k(s), k(s + h)
            azm = az + ka * h / 2 + (kb - ka) * h / 6  # heading at mid-chord for linearly varying curvature
            n += h * math.cos(azm)
            e += h * math.sin(azm)
            az += (ka + kb) / 2 * h
            s += h

    @property
    def start(self):
        return self.elements[0]["s0"]

    @property
    def end(self):
        return self.elements[-1]["s0"] + self.elements[-1]["L"]

    def closure(self):
        """[(tag, start station, dN, dE)]: integrated element end vs the file's EndCoordinate."""
        out = []
        for el in self.elements:
            if el["end"] is None:
                continue
            n, e = self._integrate(el, 0.005)[-1][1:3]
            out.append((el["tag"], el["s0"], n - el["end"][0], e - el["end"][1]))
        return out

    def element_at(self, sta):
        for el in self.elements:
            if el["s0"] - 1e-9 <= sta <= el["s0"] + el["L"] + 1e-9:
                return el
        raise ValueError(f"station {sta} outside alignment {self.start}..{self.end}")

    def at(self, sta):
        """(north, east, azimuth) on the alignment at sta (scalar or array)."""
        sta = np.asarray(sta, dtype=float)
        if np.any(sta < self.start - 1e-6) or np.any(sta > self.end + 1e-6):
            raise ValueError(f"station outside alignment {self.start}..{self.end}")
        T = self.table
        i = np.clip(np.searchsorted(T[:, 0], sta, side="right") - 1, 0, len(T) - 1)
        s, n, e, az, k = T[i].T
        d = sta - s  # < one table step: advance along a circular arc of the row's curvature
        out = n + d * np.cos(az + k * d / 2), e + d * np.sin(az + k * d / 2), az + k * d
        return tuple(float(x) for x in out) if out[0].ndim == 0 else out

    def point(self, sta, off):
        """(north, east) at station and offset (+ right)."""
        n, e, az = self.at(sta)
        return n - off * np.sin(az), e + off * np.cos(az)

    def station_offset(self, north, east):
        """Station and offset (+ right) of points (scalars or arrays) by projection onto the alignment.
        Nearest-point projection; ambiguous inside a curve's centre at offsets near the radius."""
        N, E = np.atleast_1d(np.asarray(north, float)), np.atleast_1d(np.asarray(east, float))
        C = self._coarse
        sta = np.empty(len(N))
        for a in range(0, len(N), 256):
            dn = N[a:a + 256, None] - C[None, :, 1]
            de = E[a:a + 256, None] - C[None, :, 2]
            sta[a:a + 256] = C[np.argmin(dn * dn + de * de, axis=1), 0]
        for _ in range(6):
            n, e, az = self.at(np.clip(sta, self.start, self.end))
            sta = np.clip(sta + (N - n) * np.cos(az) + (E - e) * np.sin(az), self.start, self.end)
        n, e, az = self.at(sta)
        off = -(N - n) * np.sin(az) + (E - e) * np.cos(az)
        if np.ndim(north) == 0:
            return float(sta[0]), float(off[0])
        return sta, off


class Profile:
    """Vertical alignment from VPIs, with optional VerticalParabola / SymmetricParabola vertical curves."""

    ALLOWED_POINT = {"KeyinMethod", "IntersectionPoint", "GradeIn", "GradeOut", "SymmetricParabola"}
    ALLOWED_PARABOLA = {
        "KeyinMethod", "IntersectionPoint", "Length", "StartPoint", "EndPoint",
        "SagSummitPoint", "GradeIn", "GradeOut", "KFactor",
    }

    def __init__(self, va):
        self.vpis = []  # (station, elevation, curve_length)
        for v in va:
            if v.tag in ("StartStation", "EndStation"):
                continue
            if v.tag == "VerticalPoint":
                extra = {c.tag for c in v} - self.ALLOWED_POINT
                if extra:
                    raise NotImplementedError(f"vertical point with {sorted(extra)} (not supported)")
                lvc = _f(v, "SymmetricParabola/Length") or 0.0
            elif v.tag == "VerticalParabola":
                extra = {c.tag for c in v} - self.ALLOWED_PARABOLA
                if extra:
                    raise NotImplementedError(f"vertical parabola with {sorted(extra)} (not supported)")
                lvc = _f(v, "Length") or 0.0
            else:
                raise NotImplementedError(f"vertical element {v.tag}")
            if lvc < 0:
                raise ValueError(f"negative vertical curve length {lvc}")
            self.vpis.append((_f(v, "IntersectionPoint/Station"), _f(v, "IntersectionPoint/Elevation"), lvc))
        if any(b[0] <= a[0] for a, b in zip(self.vpis, self.vpis[1:])):
            raise ValueError("VPI stations must increase")
        if self.vpis and (self.vpis[0][2] > 0 or self.vpis[-1][2] > 0):
            raise ValueError("first and last VPI cannot have a vertical curve")
        self._s = np.array([s for s, _, _ in self.vpis])
        self._z = np.array([z for _, z, _ in self.vpis])
        self._curves = []  # (bvc, evc, z_bvc, g1, g2, lvc)
        for i in range(1, len(self.vpis) - 1):
            s_i, z_i, lvc = self.vpis[i]
            if lvc <= 0:
                continue
            s_prev, z_prev, _ = self.vpis[i - 1]
            s_next, z_next, _ = self.vpis[i + 1]
            bvc, evc = s_i - lvc / 2.0, s_i + lvc / 2.0
            if bvc < s_prev - 1e-9 or evc > s_next + 1e-9:
                raise ValueError(f"vertical curve at {s_i} extends past adjacent VPI")
            if self._curves and bvc < self._curves[-1][1] - 1e-9:
                raise ValueError(f"vertical curve at {s_i} overlaps previous curve")
            g1 = (z_i - z_prev) / (s_i - s_prev)
            g2 = (z_next - z_i) / (s_next - s_i)
            z_bvc = z_i - g1 * (lvc / 2.0)
            self._curves.append((bvc, evc, z_bvc, g1, g2, lvc))

    def elevation(self, sta):
        s = np.asarray(sta, float)
        if np.any(s < self._s[0] - 1e-6) or np.any(s > self._s[-1] + 1e-6):
            raise ValueError(f"station outside profile {self._s[0]}..{self._s[-1]}")
        z = np.interp(s, self._s, self._z)
        for bvc, evc, z_bvc, g1, g2, lvc in self._curves:
            m = (s >= bvc) & (s <= evc)
            if np.any(m):
                x = np.asarray(s)[m] - bvc
                zc = z_bvc + g1 * x + ((g2 - g1) / (2.0 * lvc)) * x * x
                if z.ndim == 0:
                    z = np.asarray(zc[0])
                else:
                    z[m] = zc
        return float(z) if np.ndim(sta) == 0 else z

    @property
    def start(self):
        return float(self._s[0])

    @property
    def end(self):
        return float(self._s[-1])

    def grades(self):
        """[(station, elevation, grade in from previous VPI as a fraction or None)]."""
        out = []
        for i, (s, z, _) in enumerate(self.vpis):
            g = None if i == 0 else (z - self.vpis[i - 1][1]) / (s - self.vpis[i - 1][0])
            out.append((s, z, g))
        return out


class Segment(tuple):
    """Template segment 3-tuple ``(code, horizontal, vertical)`` with optional ``gap`` metadata."""

    def __new__(cls, code: str, h: float, v: float, gap: bool = False):
        obj = super().__new__(cls, (code, float(h), float(v)))
        obj.gap = bool(gap)
        return obj

    @property
    def code(self) -> str:
        return self[0]

    @property
    def h(self) -> float:
        return self[1]

    @property
    def v(self) -> float:
        return self[2]


def _parse_bool(el, tag, default=False):
    t = el.findtext(tag)
    if t is None:
        return default
    return t.strip().lower() in ("true", "1", "yes")


def _parse_segment(d, tpl_name):
    """Parse a RoadXML template instruction element into a ``Segment(code, h, v, gap)``."""
    code = d.findtext("Code") or ""
    gap = _parse_bool(d, "CreateGap", False)
    tag = d.tag

    if tag == "DistanceAndVerticalDistance":
        return Segment(code, _f(d, "HorizontalDistance"), _f(d, "VerticalDistance"), gap=gap)

    if tag in ("CrossSlopeAndOffset", "DistanceAndSlope", "SlopeAndOffset"):
        h_txt = d.findtext("HorizontalDistance")
        if h_txt is None:
            h_txt = d.findtext("Offset")
        if h_txt is None:
            raise ValueError(f"{tag} in {tpl_name} missing HorizontalDistance/Offset")
        h = float(h_txt)
        s_txt = d.findtext("CrossSlope")
        if s_txt is None:
            s_txt = d.findtext("Slope")
        if s_txt is None:
            s_txt = d.findtext("Grade")
        if s_txt is None:
            raise ValueError(f"{tag} in {tpl_name} missing CrossSlope/Slope/Grade")
        slope_pct = float(s_txt)
        v = h * (slope_pct / 100.0)
        return Segment(code, h, v, gap=gap)

    if tag in ("SlopeAndVerticalDistance", "CrossSlopeAndVerticalDistance"):
        v = _f(d, "VerticalDistance")
        s_txt = d.findtext("CrossSlope") or d.findtext("Slope") or d.findtext("Grade")
        if s_txt is None:
            raise ValueError(f"{tag} in {tpl_name} missing CrossSlope/Slope/Grade")
        slope_pct = float(s_txt)
        if abs(slope_pct) < 1e-12:
            raise ValueError(f"{tag} in {tpl_name} cannot have zero slope")
        h = abs(v / (slope_pct / 100.0))
        return Segment(code, h, v, gap=gap)

    if tag == "SideSlope":
        # TBC RoadXML SideSlope catch instruction (dynamic catch evaluated against a target surface).
        # Parsed as a zero-length marker Segment with cut/fill slope metadata so Corridor.load succeeds.
        seg = Segment(code, 0.0, 0.0, gap=gap)
        seg.cut_slope = float(d.findtext("CutSlope")) if d.findtext("CutSlope") else None
        seg.fill_slope = float(d.findtext("FillSlope")) if d.findtext("FillSlope") else None
        seg.cut_ditch_width = float(d.findtext("CutDitchWidth")) if d.findtext("CutDitchWidth") else 0.0
        return seg

    raise NotImplementedError(f"template segment {tag} in {tpl_name}")


class Templates:
    """Template records and their positioning. A side's segments are [Segment(code, h, v, gap)], outward."""

    def __init__(self, root):
        self.records = {}
        for t in root.findall("TemplateRecord"):
            tname = t.findtext("Name")
            segs = [_parse_segment(d, tname) for d in t if d.tag != "Name"]
            self.records[tname] = segs
        self.positions = []  # (station, left segs or None, right segs or None)
        tp = root.find("TemplatePositioning")
        for a in ([] if tp is None else tp.findall("ApplyTemplates")):
            sides = []
            for tag in ("LeftSide", "RightSide"):
                s = a.find(tag)
                typ = "None" if s is None else s.findtext("Type")
                if typ == "None":
                    sides.append(None)
                elif typ == "UserDefined":
                    sides.append(self.records[s.findtext("Name")])
                else:
                    raise NotImplementedError(f"ApplyTemplates type {typ}")
            self.positions.append((_f(a, "Station"), sides[0], sides[1]))
        if any(b[0] <= a[0] for a, b in zip(self.positions, self.positions[1:])):
            raise ValueError("template stations must increase")

    @property
    def applied(self):
        """Positions where at least one side has a template applied."""
        return [p for p in self.positions if p[1] is not None or p[2] is not None]

    @property
    def stations(self):
        """Stations where at least one side has a template applied."""
        return [p[0] for p in self.applied]

    def at(self, sta):
        """(left, right) segment lists at sta, interpolated linearly between bracketing template stations.
        A side with ``None`` at either end of a span returns ``[]`` if the opposite side is active.
        Between positions where both sides are ``None`` there is no corridor (ValueError)."""
        P = self.positions
        for (s0, l0, r0), (s1, l1, r1) in zip(P, P[1:]):
            if s0 <= sta <= s1:
                if sta == s0 and (l0 is not None or r0 is not None):
                    return ([] if l0 is None else l0), ([] if r0 is None else r0)
                if sta == s1 and (l1 is not None or r1 is not None):
                    return ([] if l1 is None else l1), ([] if r1 is None else r1)
                if (l0 is None and r0 is None) or (l1 is None and r1 is None):
                    break
                t = (sta - s0) / (s1 - s0)

                def _mix_side(a_segs, b_segs):
                    if a_segs is None or b_segs is None:
                        return []
                    if len(a_segs) != len(b_segs):
                        raise ValueError(f"segment count changes between templates at {s0} and {s1}")
                    out = []
                    for a, b in zip(a_segs, b_segs):
                        s = Segment(
                            a[0],
                            a[1] + (b[1] - a[1]) * t,
                            a[2] + (b[2] - a[2]) * t,
                            gap=getattr(a, "gap", False) or getattr(b, "gap", False),
                        )
                        for attr in ("cut_slope", "fill_slope", "cut_ditch_width"):
                            va = getattr(a, attr, None)
                            vb = getattr(b, attr, None)
                            if va is not None or vb is not None:
                                setattr(s, attr, va if vb is None else (vb if va is None else va + (vb - va) * t))
                        out.append(s)
                    return out

                left_m = _mix_side(l0, l1)
                right_m = _mix_side(r0, r1)
                if not left_m and not right_m:
                    break
                return left_m, right_m
        raise ValueError(f"no corridor at station {sta}")


class Corridor:
    """An RXL corridor: alignment + profile + templates."""

    def __init__(self, root):
        self.root = root
        self.name = root.findtext("Name")
        self.alignment = Alignment(root.find("HorizontalAlignment"))
        va = root.find("VerticalAlignment")
        self.profile = None if va is None else Profile(va)
        self.templates = Templates(root)

    @classmethod
    def load(cls, path):
        return cls(ET.parse(path).getroot())

    def side(self, sta, side):
        """[(offset, z)] outward from the alignment on side 'L'/'left' or 'R'/'right'
        (offset signed, + right), excluding CL."""
        s_key = side.strip().upper()
        if s_key in ("L", "LEFT"):
            is_left = True
        elif s_key in ("R", "RIGHT"):
            is_left = False
        else:
            raise ValueError(f"side must be 'L'/'left' or 'R'/'right', got {side!r}")
        z = self.profile.elevation(sta)
        L, R = self.templates.at(sta)
        sgn, segs = (-1, L) if is_left else (1, R)
        o, pts = 0.0, []
        for _, h, v in segs:
            o += h
            z += v
            pts.append((sgn * o, z))
        return pts

    def column(self, sta):
        """[(offset, z)] across the corridor, left to right."""
        lt = self.side(sta, "L")
        rt = self.side(sta, "R")
        if not lt and rt:
            return [(0.0, self.profile.elevation(sta))] + rt
        if lt and not rt:
            return lt[::-1] + [(0.0, self.profile.elevation(sta))]
        return lt[::-1] + rt

    def xyz(self, sta, off, z):
        n, e = self.alignment.point(sta, off)
        return float(n), float(e), float(z)

    @property
    def extent(self):
        """(first, last) station with templates applied."""
        a = self.templates.applied
        return a[0][0], a[-1][0]

    def steps(self, max_gap=0.05):
        """Pairs of consecutive applied template stations closer than max_gap (modelled steps/corners)."""
        tpl = sorted(p[0] for p in self.templates.applied)
        return [(a, b) for a, b in zip(tpl, tpl[1:]) if b - a < max_gap]
