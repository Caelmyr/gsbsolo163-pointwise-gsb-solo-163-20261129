"""Read original dial marks and the saved geometry on a same-grid repeat."""
import numpy as np
from scipy.ndimage import binary_erosion, label

from .colour import luminance_from_frame
from .cover import share, summaries
from .graduations import ink_ceiling
from .pointer import dark_limit, point_light, ray_pixels
from .spatial import image_points, read_polygon
from .values import InputError, integer, mapping, rounded, value_range


def aligned_geometry(frame, params, key):
    guide = mapping(params[key], "Saved original dial geometry")
    spacing = value_range(guide.get("scale_mm"), "Saved pixel spacing", .001, 10)
    if guide.get("grid") != list(frame.shape) or abs(spacing/frame.metadata.mm_per_pixel-1) > .005:
        raise InputError("Use an already aligned repeat with the stored grid and original pixel spacing.")
    points = image_points(guide.get("path"), frame.shape, "Saved native detector positions", 2, frame.valid.size)
    return guide, np.rint(points).astype(int)


def capture_trace(frame, points):
    selected = np.zeros(frame.shape, dtype=bool)
    y,x = points[:,1], points[:,0]
    selected[y,x] = True
    return selected


def needle_repeat(frame, params):
    if "needle_finding" in params:
        guide, points = aligned_geometry(frame, params, "needle_finding")
        selected = capture_trace(frame, points)
        cutoff = dark_limit(guide)
        vertices = [points[0].tolist(),points[-1].tolist()]
    else:
        vertices, selected = read_polygon(params.get("points"), frame.shape)
        vertices = vertices.tolist()
        cutoff = dark_limit(params)
    light, native = luminance_from_frame(frame)
    measured = selected & native
    dark = measured & (light <= cutoff)
    total, known, falling = int(selected.sum()),int(measured.sum()),int(dark.sum())
    return {
        "title": "Needle repeat check", "annotation": vertices,
        "statistics": {
            "expected_original_positions": total, "observed_rail_points": known,
            "dark_rail_points": falling, "original_coverage": share(known,total),
            "dark_rail_fraction": share(falling,known),
        },
        "legend": "Reads the measured original rail on the aligned dial repeat.",
    }, {"main": np.where(measured,light,np.nan), "support": measured, "selection": dark,
         "uncertain": selected & ~native}


def graduation_repeat(frame, params):
    light, native = luminance_from_frame(frame)
    if "graduation_finding" in params:
        guide, points = aligned_geometry(frame, params, "graduation_finding")
        selected = capture_trace(frame, points)
        cutoff = ink_ceiling(guide)
        border = [points[0].tolist(), points[len(points)//2].tolist(), points[-1].tolist()]
        original_marks = guide.get("ticks", [])
    else:
        border, selected = read_polygon(params.get("points"),frame.shape)
        border = border.tolist()
        cutoff = ink_ceiling(params)
        original_marks = []
    measured = selected & native
    ink = measured & (light <= cutoff)
    ticks = []
    for mark in original_marks:
        point = mark.get("source_xy")
        x, y = image_points([point],frame.shape,"Saved tick",1,1)[0].astype(int)
        current = point_light(light, native, [x,y])
        ticks.append({"source_xy":[int(x),int(y)],"original_measured_now": current is not None,
                      "original_ink_now": current <= cutoff if current is not None else None})
    return {
        "title":"Graduation repeat check", "annotation":border,
        "statistics":{"expected_arc_positions":int(selected.sum()),"observed_arc_points":int(measured.sum()),
                      "dark_arc_points":int(ink.sum()),"arc_coverage":share(measured.sum(),selected.sum())},
        "ticks":ticks, "legend":"Checks native observations along the stored degree ring and its recorded tick positions.",
    }, {"main":np.where(measured,light,np.nan),"support":measured,"selection":ink,"uncertain":selected & ~native}


def paired_needle(first, second, params):
    if second.shape!=first.shape or abs(second.metadata.mm_per_pixel/first.metadata.mm_per_pixel-1)>.005:
        raise InputError("Use already aligned dial frames at one detector spacing.")
    h,w = first.shape
    endpoints=image_points(params.get("points") or [[w*.5,h*.53],[w*.28,h*.30]],first.shape,
                           "Original fixed needle span",2,2)
    path=ray_pixels(*np.rint(endpoints).astype(int))
    selected=capture_trace(first,path)
    a,support_a=luminance_from_frame(first)
    b,support_b=luminance_from_frame(second)
    common=selected & support_a & support_b
    cutoff=dark_limit(params)
    dark_a=common & (a<=cutoff)
    dark_b=common & (b<=cutoff)
    return {
        "title":"Paired needle dark support", "annotation":endpoints.tolist(),
        "statistics":{"joint_original_points":int(common.sum()),"stable_dark_original_points":int((dark_a&dark_b).sum()),
                      "dark_first_only":int((dark_a&~dark_b).sum()),"dark_second_only":int((dark_b&~dark_a).sum())},
        "legend":"Compares one marked shaft line across jointly observed original detector positions.",
    }, {"main":np.where(common,b-a,np.nan),"support":common,"selection":dark_a^dark_b,
         "uncertain":selected & ~common}


def original_face_reference(frame,params):
    vertices,area=read_polygon(params.get("points"),frame.shape)
    light,native=luminance_from_frame(frame)
    measured=area & native
    threshold=value_range(params.get("clear_minimum",.40),"Minimum measured clear face light",.01,.96)
    clear=measured & (light>=threshold)
    field=light[clear]
    return {
        "title":"Clear dial-face reference","annotation":vertices.tolist(),
        "statistics":{"measured_face_pixels":int(measured.sum()),"clear_face_pixels":len(field),
                     "median_clear_face_light":rounded(np.median(field),6) if len(field) else None,
                     "lowest_clear_decile":rounded(np.quantile(field,.1),6) if len(field) else None},
        "legend":"Reports original light levels from an exposed dial background window.",
    }, {"main":np.where(measured,light,np.nan),"support":measured,"selection":clear}


def rim_shadows(frame,params):
    vertices,area=read_polygon(params.get("points"),frame.shape)
    light,native=luminance_from_frame(frame)
    radius=integer(params.get("rim_px",3),"Original face rim width",1,20)
    strip=area & ~binary_erosion(area,iterations=radius)
    measured=strip & native
    dark=measured & (light<=dark_limit(params))
    rows=[{"original_row":int(y),"expected_rim_pixels":int(strip[y].sum()),"measured_rim_pixels":int(measured[y].sum()),
           "dark_rim_pixels":int(dark[y].sum())} for y in np.flatnonzero(strip.any(axis=1))]
    return {
        "title":"Dial bezel rim shadows","annotation":vertices.tolist(),
        "statistics":{"rim_expected_pixels":int(strip.sum()),"rim_measured_pixels":int(measured.sum()),
                      "rim_dark_pixels":int(dark.sum())},
        "rows":rows,"legend":"Separates actually observed rim shadows from missing detector coverage.",
    }, {"main":np.where(measured,light,np.nan),"support":measured,"selection":dark,"uncertain":strip&~native}


def print_marks(frame,params):
    vertices,area=read_polygon(params.get("points"),frame.shape)
    light,native=luminance_from_frame(frame)
    measured=area & native
    dark=measured & (light<=ink_ceiling(params))
    parts,count=label(dark)
    minimum=integer(params.get("minimum_pixels",4),"Minimum printing feature size",1,20000)
    marks=summaries(parts,light,frame.metadata.mm_per_pixel,minimum,80)
    accepted=np.isin(parts,[mark["patch"] for mark in marks])
    return {
        "title":"Connected dial print marks","annotation":vertices.tolist(),
        "statistics":{"native_face_pixels":int(measured.sum()),"connected_mark_count":count,
                      "retained_print_marks":len(marks),"retained_ink_pixels":int(accepted.sum())},
        "marks":marks,"legend":"Maps separate dark print regions on the native dial photograph.",
    }, {"main":np.where(measured,light,np.nan),"support":measured,"selection":accepted}


def face_cells(frame, params):
    vertices, area = read_polygon(params.get("points"), frame.shape)
    light,native = luminance_from_frame(frame)
    observed = area & native
    dark = observed & (light <= dark_limit(params))
    step = integer(params.get("cell_px", 16), "Original face tile width", 3, 100)
    cells = []
    for y in range(0,frame.shape[0],step):
        for x in range(0,frame.shape[1],step):
            sl = np.s_[y:y+step,x:x+step]
            known = int(observed[sl].sum())
            if known:
                shade = int(dark[sl].sum())
                cells.append({"original_row":y,"original_column":x,"original_pixels":known,
                              "dark_pixels":shade,"dark_share":share(shade,known)})
    return {
        "title":"Detector cells on dial face","annotation":vertices.tolist(),
        "statistics":{"reported_cells":len(cells),"native_face_pixels":int(observed.sum()),
                     "dark_face_pixels":int(dark.sum())},
        "cells":cells,"legend":"Reads source support and dark fraction on fixed original detector tiles.",
    }, {"main":np.where(observed,light,np.nan),"support":observed,"selection":dark}
