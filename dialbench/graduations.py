"""Sample printed scales on native detector arcs given a reference hub and radii."""
import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import image_points
from .values import InputError, rounded, value_range


def ink_ceiling(params):
    return value_range(params.get("ink_maximum", .23), "Maximum graduation ink light", .01, .93)


def default_ring_marks(shape):
    h, w = shape
    radius = min(h, w)*.325
    return [[w*.50,h*.53], [w*.50+radius,h*.53], [w*.50+radius*1.10,h*.53]]


def graduations_edges(shape, origin, radius, start, end):
    """Store each unique absolute original pixel with its actual polar heading."""
    if radius < 8:
        raise InputError("Choose a graduation ring at least eight pixels from the hub.")
    angles = np.linspace(start, end, max(3, int(np.ceil(radius*np.deg2rad(end-start)*1.9))))
    radians = np.deg2rad(angles)
    ideal = np.c_[np.cos(radians), np.sin(radians)]*radius+origin
    pixels = np.rint(ideal).astype(int)
    _, appeared = np.unique(pixels, axis=0, return_index=True)
    points = pixels[np.sort(appeared)]
    h, w = shape
    if np.any(points[:,0]<0) or np.any(points[:,0]>=w) or np.any(points[:,1]<0) or np.any(points[:,1]>=h):
        raise InputError("Keep the entire chosen graduation arc inside this original detector image.")
    actual = points-origin
    headings = np.degrees(np.arctan2(actual[:,1], actual[:,0]))
    headings = start + (headings-start+180)%360-180
    headings[headings < start-3] += 360
    return points, headings


def observed_marks(ink):
    indices = np.flatnonzero(ink)
    if not len(indices):
        return []
    groups = np.split(indices, np.flatnonzero(np.diff(indices)>1)+1)
    return [(int(group[0]), int(group[-1])) for group in groups]


def angular_span(params):
    start = value_range(params.get("start_degrees", 192), "Beginning heading", 0, 360)
    end = value_range(params.get("end_degrees", 348), "Ending heading", 0, 360)
    if end-start < 12 or end-start > 175:
        raise InputError("Use an increasing angular window spanning between 12 and 175 degrees.")
    return start, end


def arc_ledger(frame, params):
    marks = image_points(params.get("points") or default_ring_marks(frame.shape), frame.shape,
                         "Dial hub and two scale ring marks", 3, 3)
    origin, a, b = marks
    if abs(np.linalg.norm(a-origin)-np.linalg.norm(b-origin)) < 1:
        raise InputError("Mark two distinct graduation rings at least one pixel apart.")
    cutoff = ink_ceiling(params)
    start, end = angular_span(params)
    light, native = luminance_from_frame(frame)
    requested = np.zeros(frame.shape,dtype=bool)
    ink_plane = np.zeros(frame.shape,dtype=bool)
    results = []
    for number, placement in enumerate((a, b), start=1):
        radius = float(np.linalg.norm(placement-origin))
        pixels, angles = graduations_edges(frame.shape, origin, radius, start, end)
        y, x = pixels[:,1], pixels[:,0]
        requested[y, x] = True
        measured = native[y,x]
        ink = measured & (light[y,x] <= cutoff)
        ink_plane[y,x] |= ink
        ticks = []
        for first, last in observed_marks(ink):
            mid = (first+last)//2
            ticks.append({"source_xy": pixels[mid].tolist(), "heading_degrees": rounded(angles[mid], 5),
                          "trace_start_index": first, "trace_end_index": last, "ink_pixels": last-first+1})
        spacing = np.diff([tick["heading_degrees"] for tick in ticks])
        results.append({
            "ring": number, "origin_xy": origin.tolist(), "radius_px": rounded(radius, 6),
            "path": pixels.tolist(), "original_arc_pixels": len(pixels), "observed_arc_pixels": int(measured.sum()),
            "original_ink_pixels": int(ink.sum()), "ticks": ticks, "listed_ticks": len(ticks),
            "median_pitch_degrees": rounded(np.median(spacing), 5) if len(spacing) else None,
            "anchor_xy": ticks[len(ticks)//2]["source_xy"] if ticks else None,
            "grid": list(frame.shape), "scale_mm": frame.metadata.mm_per_pixel, "ink_maximum": cutoff,
        })
    chosen = max(results, key=lambda track: track["listed_ticks"])
    valid = requested & native
    return {
        "title": "Graduation arc ledger", "annotation": marks.tolist(),
        "statistics": {"listed_rings": len(results), "observed_arc_pixels": int(valid.sum()),
                       "most_ticks_in_a_ring": chosen["listed_ticks"]},
        "rings": results, "guidance": chosen,
        "legend": "Reads separate dark printed ticks from native pixels sampled on each marked scale ring.",
    }, {"main": np.where(valid, light, np.nan), "support": valid, "selection": ink_plane, "path": requested}


def arc_profile(frame, params):
    h,w = frame.shape
    centre = [w*.50,h*.53]
    marks = image_points(params.get("points") or [centre,[centre[0]+min(h,w)*.33,centre[1]]],frame.shape,
                         "Dial hub and one measured ring",2,2)
    radius = float(np.linalg.norm(marks[1]-marks[0]))
    pixels, angles = graduations_edges(frame.shape,marks[0],radius,*angular_span(params))
    light,native = luminance_from_frame(frame)
    trace = np.zeros(frame.shape,dtype=bool)
    y,x = pixels[:,1],pixels[:,0]
    trace[y,x] = True
    valid = native & trace
    ink = valid & (light <= ink_ceiling(params))
    return {
        "title": "Original arc light profile", "annotation": marks.tolist(),
        "statistics": {"sampled_arc_pixels": len(pixels), "observed_arc_pixels": int(valid.sum()),
                       "dark_arc_pixels": int(ink.sum()), "coverage": share(valid.sum(),len(pixels))},
        "profile": {"heading_degrees": [rounded(deg,5) for deg in angles], "original_xy":pixels.tolist(),
                    "luminance": [rounded(light[cy,cx],6) if native[cy,cx] else None for cx,cy in pixels]},
        "legend": "Lists measured original detector pixels along a marked scale arc.",
    }, {"main": np.where(valid,light,np.nan), "support":valid,"selection":ink,"path":trace}
