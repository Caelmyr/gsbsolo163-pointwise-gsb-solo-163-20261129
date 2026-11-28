"""Native straight pointer rails from one marked hub and two observed tips."""
import numpy as np

from .colour import luminance_from_frame
from .cover import share
from .spatial import image_points, read_polygon
from .values import InputError, integer, rounded, value_range


def dark_limit(params):
    return value_range(params.get("dark_maximum", .23), "Maximum pointer dark light", .01, .93)


def default_markers(shape):
    height, width = shape
    return [[width*.50, height*.53], [width*.28, height*.30], [width*.66, height*.23]]


def ray_pixels(hub, tip):
    length = np.linalg.norm(tip-hub)
    if length < 9:
        raise InputError("Choose a visible rail at least nine pixels away from the original hub.")
    ticks = np.rint(np.linspace(hub, tip, int(np.ceil(length))+1)).astype(int)
    keep = np.r_[True, np.any(np.diff(ticks, axis=0) != 0, axis=1)]
    return ticks[keep]


def point_light(light, native, mark):
    x, y = mark
    h, w = native.shape
    return rounded(light[y, x], 8) if 0 <= x < w and 0 <= y < h and native[y, x] else None


def rail_stations(points, hub, tip, step, light, native):
    axis = (tip-hub)/np.linalg.norm(tip-hub)
    offset = np.rint(np.array([-axis[1], axis[0]])*step).astype(int)
    stations = []
    for p in points:
        left, right = p+offset, p-offset
        stations.append({
            "centre_xy": p.tolist(), "left_xy": left.tolist(), "right_xy": right.tolist(),
            "centre_light": point_light(light, native, p),
            "left_light": point_light(light, native, left), "right_light": point_light(light, native, right),
        })
    return stations


def pointer_ledger(frame, params):
    positions = image_points(params.get("points") or default_markers(frame.shape), frame.shape,
                             "Dial hub and two observed tips", 3, 3)
    hub, a, b = np.rint(positions).astype(int)
    if np.array_equal(a, b):
        raise InputError("Choose two different original needle tips.")
    light, native = luminance_from_frame(frame)
    cutoff = dark_limit(params)
    step = integer(params.get("flank_offset_px", 1), "Distance to each rail flank", 1, 12)
    requested = np.zeros(frame.shape, dtype=bool)
    candidates = []
    for number, tip in enumerate((a, b), start=1):
        path = ray_pixels(hub, tip)
        y, x = path[:, 1], path[:, 0]
        requested[y, x] = True
        observed = native[y, x]
        dark = observed & (light[y, x] <= cutoff)
        terminal = rail_stations(path[-5:], hub, tip, step, light, native)
        relative = (tip-hub).astype(float)
        candidates.append({
            "rail": number, "hub_xy": hub.tolist(), "tip_xy": tip.tolist(),
            "path": path.tolist(), "rail_pixels": len(path),
            "measured_original_pixels": int(observed.sum()), "dark_original_pixels": int(dark.sum()),
            "dark_fraction": share(dark.sum(), observed.sum()),
            "angle_degrees": rounded(np.degrees(np.arctan2(relative[1], relative[0])) % 360, 5),
            "terminal_stations": terminal,
            "grid": list(frame.shape), "scale_mm": frame.metadata.mm_per_pixel, "dark_maximum": cutoff,
        })
    default = max(candidates, key=lambda item: item["dark_original_pixels"])
    observed = requested & native
    return {
        "title": "Needle rail ledger", "annotation": [hub.tolist(),a.tolist(),hub.tolist(),b.tolist()],
        "statistics": {"listed_needle_rails": len(candidates), "observed_rail_pixels": int(observed.sum()),
                      "default_dark_pixels": default["dark_original_pixels"]},
        "rails": candidates, "guidance": default,
        "legend": "Reads actual hub-to-tip pixels and original light at the five terminal centre-and-flank stations.",
    }, {"main": np.where(observed, light, np.nan), "support": observed, "selection": observed & (light <= cutoff)}


def axial_profile(frame, params):
    height, width = frame.shape
    vertices = image_points(params.get("points") or [[width*.40, height*.47], [width*.50, height*.53]],
                            frame.shape, "Pointer axial profile", 2, 2)
    start, end = np.rint(vertices).astype(int)
    path = ray_pixels(start, end)
    light, native = luminance_from_frame(frame)
    trace = np.zeros(frame.shape, dtype=bool)
    y, x = path[:, 1], path[:, 0]
    trace[y, x] = True
    observed = trace & native
    dark = observed & (light <= dark_limit(params))
    return {
        "title": "Original pointer axial profile", "annotation": vertices.tolist(),
        "statistics": {"original_path_pixels": len(path), "observed_path_pixels": int(observed.sum()),
                       "dark_original_path_pixels": int(dark.sum())},
        "profile": {"distance": list(range(len(path))), "original_xy": path.tolist(),
                    "luminance": [point_light(light, native, point) for point in path]},
        "legend": "Reads ordered original pixels along a fixed source pointer line.",
    }, {"main": np.where(observed, light, np.nan), "support": observed, "selection": dark, "path": trace}


def silhouette(frame, params):
    vertices, marked = read_polygon(params.get("points"), frame.shape)
    light, native = luminance_from_frame(frame)
    observed = marked & native
    shaded = observed & (light <= dark_limit(params))
    size = frame.metadata.mm_per_pixel
    return {
        "title": "Observed pointer silhouette", "annotation": vertices.tolist(),
        "statistics": {"measured_original_pixels": int(observed.sum()), "dark_original_pixels": int(shaded.sum()),
                       "dark_area_mm2": rounded(shaded.sum()*size**2, 6),
                       "original_coverage": share(observed.sum(), marked.sum())},
        "legend": "Measures dark pointer area within a marked original observation window.",
    }, {"main": np.where(observed, light, np.nan), "support": observed, "selection": shaded}
