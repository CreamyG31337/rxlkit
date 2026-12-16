"""Build Trimble RoadXML (.rxl) corridor files from PIs, PVIs, and templates."""
import math
from xml.sax.saxutils import escape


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


def build_rxl(spec):
    """Build a Trimble RoadXML 6.4 string from a corridor spec dict."""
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
                    '      <ApplySuperelevation>false</ApplySuperelevation>',
                    '      <ApplyWidening>false</ApplyWidening>',
                    f'      <HorizontalDistance>{h:.8f}</HorizontalDistance>',
                    f'      <CrossSlope>{slope_pct:.8f}</CrossSlope>',
                    '      <ApplyRollover>false</ApplyRollover>',
                    '      <RolloverGrade />',
                    f'      <CreateGap>{gap_str}</CreateGap>',
                    '    </CrossSlopeAndOffset>',
                ]
            else:
                h = float(seg["h"])
                v = float(seg["v"])
                out += [
                    '    <DistanceAndVerticalDistance>',
                    f'      <Code>{code}</Code>',
                    '      <ApplySuperelevation>false</ApplySuperelevation>',
                    '      <ApplyWidening>false</ApplyWidening>',
                    f'      <HorizontalDistance>{h:.8f}</HorizontalDistance>',
                    f'      <VerticalDistance>{v:.8f}</VerticalDistance>',
                    '      <ApplyRollover>false</ApplyRollover>',
                    '      <RolloverGrade />',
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

    out.append('</TrimbleRoad>')
    return '\n'.join(out) + '\n'


def write_rxl(path, spec):
    """Write a Trimble RoadXML (.rxl) file from a corridor spec dict."""
    with open(path, 'w', encoding='utf-8', newline='\r\n') as fh:
        fh.write(build_rxl(spec))
