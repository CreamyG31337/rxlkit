"""rxlkit: read and build Trimble RoadXML (.rxl) corridors and turn them into checked LandXML TIN surfaces."""
from .builder import (
    build_rxl,
    expand_templates,
    load_slope_table,
    resolve_reference_lines,
    sample_reference_line,
    save_slope_table,
    write_rxl,
)
from .daylight import TinSampler, daylight_ray, daylight_section, resolve_daylight
from .earthwork import corridor_earthwork, write_earthwork_csv
from .landxml import (
    LandXMLAlignment,
    LandXMLProfile,
    PlanFeature,
    Surface,
    read_alignment,
    read_alignments,
    read_plan_features,
    read_profiles,
    read_surface,
    read_surfaces,
    sample_segments,
    segment_length,
    write_dxf_features,
    write_plan_features,
    write_surfaces,
)
from .junctions import (
    clip_tin_outside_alignment,
    structure_layer_features,
    structure_layer_surface,
    structure_layer_surfaces,
    trim_rxl,
)
from .reports import (
    batter_conformance,
    corridor_definition,
    format_definition_text,
    key_stations,
    soe_rows,
    write_batter_csv,
    write_definition_report,
    write_soe_csv,
)
from .roadxml import Alignment, Corridor, Profile, Segment, SuperelevationTable, Templates
from .stations import excel_sta_format, fmt_sta, parse_sta
from .surfaces import channel_surface, corridor_features, wall_features, wall_surface
from .template_rules import resolve_conditionals, resolve_surface_drapes

__version__ = "0.1.0"
