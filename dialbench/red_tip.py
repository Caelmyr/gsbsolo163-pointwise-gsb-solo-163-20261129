"""Pure-red needle-tip reading and single zero-bias / positive-gain calibration.

The reader accepts exactly two coefficients, used for every standard point:

    reading_ma = zero_bias_ma + gain_ma_per_degree * needle_angle_deg

where the needle angle is measured from the unique pure-red tip mark around
the common original hub (0 degrees points right, 90 degrees points up).
"""
import numpy as np
from scipy.optimize import linprog
from scipy.ndimage import label as connected_label

from .values import InputError, rounded, value_range


# Pure-red acceptance gates on the original 8-bit detector channels.
RED_FLOOR = 180
NON_RED_CEILING = 90
RED_DOMINANCE = 90

# Bounds for the coefficients that can actually be entered into the reader.
BIAS_LIMIT = 100.0
GAIN_LIMIT = 20.0
COEFFICIENT_DIGITS = 6


def hub_point(params, shape):
    from .spatial import image_points
    default = [[shape[1] * .50, shape[0] * .53]]
    points = image_points(params.get("hub") or default, shape, "Common original hub", 1, 1)
    return np.rint(points[0]).astype(int)


def pure_red_mask(frame):
    """Boolean plane of the unique measured pure-red mark on the original grid."""
    rgb = np.asarray(frame.rgb, dtype=np.int16)
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return (
        frame.valid
        & (red >= RED_FLOOR)
        & (green <= NON_RED_CEILING)
        & (blue <= NON_RED_CEILING)
        & (red - np.maximum(green, blue) >= RED_DOMINANCE)
    )


def _red_component(mask):
    parts, count = connected_label(mask)
    if count == 0:
        return None
    sizes = np.bincount(parts.ravel())
    sizes[0] = 0
    if count > 1:
        raise InputError("More than one pure-red tip mark is visible; the needle cell is not unique.")
    identity = int(np.argmax(sizes))
    ys, xs = np.nonzero(parts == identity)
    return xs, ys, int(sizes[identity])


def read_red_tip(frame, hub):
    """Return the unique pure-red tip cell, its angle and the red component mask."""
    red_mask = pure_red_mask(frame)
    component = _red_component(red_mask)
    if component is None:
        return None
    xs, ys, size = component
    # The observed tip is the farthest red cell from the common hub.
    distances = np.hypot(xs - hub[0], ys - hub[1])
    index = int(np.argmax(distances))
    tip = np.array([int(xs[index]), int(ys[index])])
    relative = tip - hub
    angle = float(np.degrees(np.arctan2(-relative[1], relative[0])) % 360)
    return {
        "tip_xy": tip.tolist(), "angle_degrees": rounded(angle, 5),
        "red_pixels": size, "red_mask": red_mask,
        "radius_px": rounded(float(np.hypot(*relative)), 3),
    }


def standard_rows(params):
    rows = params.get("standards")
    if not isinstance(rows, list) or not rows:
        raise InputError("Provide at least one current standard with applied current and tolerance.")
    parsed = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise InputError(f"Standard {index} must be an object.")
        applied = value_range(row.get("applied_ma"), f"Standard {index} applied current (mA)", -1000, 1000)
        tolerance = value_range(row.get("tolerance_ma"), f"Standard {index} absolute tolerance (mA)", 1e-6, 100)
        precision = row.get("precision", "standard")
        if precision not in ("standard", "narrow"):
            raise InputError(f"Standard {index} precision must be 'standard' or 'narrow'.")
        ordinary = tolerance
        if precision == "narrow":
            ordinary = value_range(
                row.get("ordinary_tolerance_ma", tolerance),
                f"Standard {index} ordinary tolerance (mA)", 1e-6, 100,
            )
            if ordinary < tolerance:
                raise InputError(f"Standard {index} ordinary tolerance must be at least its narrow tolerance.")
        parsed.append({
            "code": str(row.get("code") or f"S{index}")[:24], "applied_ma": applied,
            "tolerance_ma": tolerance, "ordinary_tolerance_ma": ordinary, "precision": precision,
        })
    return parsed


def _feasible(angles, applied, tolerance, *, gain_floor=1e-6):
    """Chebyshev-centre LP for one (bias, gain > 0) pair inside every band."""
    angles = np.asarray(angles, dtype=float)
    applied = np.asarray(applied, dtype=float)
    tolerance = np.asarray(tolerance, dtype=float)
    # Variables: bias, gain, slack r (largest normalised residual to minimise).
    # |bias + gain*a - I| / t <= r  -> two half-spaces per standard.
    aub, bub = [], []
    for angle, current, band in zip(angles, applied, tolerance, strict=True):
        aub.append([1.0 / band, angle / band, -1.0])
        bub.append(current / band)
        aub.append([-1.0 / band, -angle / band, -1.0])
        bub.append(-current / band)
    result = linprog(
        c=[0.0, 0.0, 1.0],
        A_ub=np.array(aub, dtype=float), b_ub=np.array(bub, dtype=float),
        bounds=[(-BIAS_LIMIT, BIAS_LIMIT), (gain_floor, GAIN_LIMIT), (0.0, None)],
        method="highs",
    )
    if not result.success:
        return None
    bias, gain, residual = (float(v) for v in result.x)
    if residual > 1.0 + 1e-7:
        return None
    return {"bias": bias, "gain": gain, "residual": min(residual, 1.0)}


def _enterable(value):
    """Round to the digits the reader field accepts."""
    return round(value, COEFFICIENT_DIGITS)


def _residual_vector(bias, gain, angles, applied, tolerance):
    angles = np.asarray(angles, dtype=float)
    return np.abs(bias + gain * angles - np.asarray(applied, dtype=float)) / np.asarray(tolerance, dtype=float)


def fit_calibration(readings):
    """Find one enterable coefficient pair and the per-point commitments."""
    angles = [item["angle_degrees"] for item in readings]
    applied = [item["applied_ma"] for item in readings]
    narrow_bands = [item["tolerance_ma"] for item in readings]
    ordinary_bands = [item["ordinary_tolerance_ma"] for item in readings]
    narrow = [item["precision"] == "narrow" for item in readings]

    # The base table must satisfy every ordinary band with one zero bias and
    # one strictly positive gain.  Narrow points never loosen this table.
    base = _feasible(angles, applied, ordinary_bands)
    if base is None:
        return {
            "calibrated": False,
            "reason": "The ordinary tolerance bands contradict each other: no single zero bias and positive gain satisfies every standard.",
        }

    # A narrow work point is only kept when one common pair covers every
    # ordinary band and its tight band.  First try all narrow points jointly;
    # if that is impossible, keep at most one of them and downgrade the rest.
    narrow_indexes = [i for i, flag in enumerate(narrow) if flag]
    narrow_plan = []
    if narrow_indexes:
        # Joint attempt: every narrow point at its tight band, together with
        # every ordinary band, under one common coefficient pair.
        joint_bands = list(ordinary_bands)
        for i in narrow_indexes:
            joint_bands[i] = narrow_bands[i]
        if _feasible(angles, applied, joint_bands) is not None:
            narrow_plan = list(narrow_indexes)
        else:
            # Keep at most one tight work point: that narrow band must remain
            # satisfiable together with every ordinary band.
            for i in narrow_indexes:
                candidate_bands = list(ordinary_bands)
                candidate_bands[i] = narrow_bands[i]
                if _feasible(angles, applied, candidate_bands) is not None:
                    narrow_plan = [i]
                    break
    narrow_codes = [readings[i]["code"] for i in narrow_plan]

    # The promised bands are tight only for the kept narrow points; everything
    # else is promised at ordinary precision.  The chosen coefficients are the
    # Chebyshev centre of this exact promised region, so the enterable rounding
    # stays inside every band the ledger actually commits to.
    promised_bands = [
        narrow_bands[i] if (narrow[i] and readings[i]["code"] in narrow_codes) else ordinary_bands[i]
        for i in range(len(readings))
    ]
    promised = _feasible(angles, applied, promised_bands)
    if promised is None:
        return {
            "calibrated": False,
            "reason": "The promised tolerance bands contradict each other; no enterable coefficient pair qualifies.",
        }
    chosen_bias = _enterable(promised["bias"])
    chosen_gain = max(_enterable(promised["gain"]), 10 ** (-COEFFICIENT_DIGITS))
    residual = _residual_vector(chosen_bias, chosen_gain, angles, applied, promised_bands)
    if float(residual.max()) > 1.0 + 1e-7:
        return {
            "calibrated": False,
            "reason": "Rounding to the reader's enterable coefficient digits breaks a promised tolerance band.",
        }

    commitments = []
    for item in readings:
        if item["precision"] != "narrow":
            status = "ordinary"
        elif item["code"] in narrow_codes:
            status = "narrow"
        else:
            status = "ordinary-only"
        commitments.append({"code": item["code"], "precision": item["precision"], "commitment": status})

    downgraded = [item["code"] for item in commitments if item["commitment"] == "ordinary-only"]
    if not narrow_indexes:
        reason = "All standards pass at their ordinary tolerances with one coefficient pair."
    elif not downgraded:
        if len(narrow_indexes) == 1:
            reason = "The high-precision work point keeps its narrow tolerance with the same coefficients."
        else:
            reason = "Both high-precision work points keep their narrow tolerance with the same coefficients."
    elif narrow_codes:
        reason = (
            "Only one narrow work point could be kept (" + narrow_codes[0] + "); "
            + ", ".join(downgraded)
            + " is delivered at ordinary precision because no common pair covers every narrow band."
        )
    else:
        reason = (
            "No common coefficient pair covers the narrow bands; "
            + ", ".join(downgraded) + " are delivered at ordinary precision only."
        )
    return {
        "calibrated": True, "reason": reason,
        "zero_bias_ma": rounded(chosen_bias, COEFFICIENT_DIGITS),
        "gain_ma_per_degree": rounded(chosen_gain, COEFFICIENT_DIGITS),
        "narrow_kept": narrow_codes, "narrow_downgraded": downgraded,
        "commitments": commitments,
    }
