"""Needle-rail calibration ledger and red-tip repeat check operations."""
import numpy as np

from .red_tip import fit_calibration, hub_point, read_red_tip, standard_rows
from .values import InputError, mapping, rounded, value_range


def _shared_grid(frames):
    shape = frames[0].shape
    for frame in frames[1:]:
        if frame.shape != shape:
            raise InputError("Every calibration photo must share the same original detector grid.")
        if abs(frame.metadata.mm_per_pixel / frames[0].metadata.mm_per_pixel - 1) > .005:
            raise InputError("Every calibration photo must use the same original pixel spacing.")
    return shape


def calibration_ledger(frames, params):
    """Read each standard photo's pure-red tip and fit one reader coefficient pair."""
    shape = _shared_grid(frames)
    hub = hub_point(params, shape)
    standards = standard_rows(params)
    if len(standards) != len(frames):
        raise InputError("Provide one current-standard row (applied current and tolerance) per selected photo.")

    readings, missing = [], []
    selection = np.zeros(shape, dtype=bool)
    support = np.zeros(shape, dtype=bool)
    main = np.full(shape, np.nan, dtype=float)
    for frame, standard in zip(frames, standards, strict=True):
        tip = read_red_tip(frame, hub)
        support |= frame.valid
        row = {
            "code": standard["code"], "capture": frame.metadata.name,
            "applied_ma": standard["applied_ma"], "tolerance_ma": standard["tolerance_ma"],
            "ordinary_tolerance_ma": standard["ordinary_tolerance_ma"],
            "precision": standard["precision"], "tip_xy": None, "angle_degrees": None,
            "red_pixels": 0, "reading_ma": None, "error_ma": None, "within_band": None,
        }
        if tip is None:
            missing.append(standard["code"])
            readings.append(row)
            continue
        selection |= tip["red_mask"]
        main[tip["red_mask"]] = tip["angle_degrees"]
        row.update({
            "tip_xy": tip["tip_xy"], "angle_degrees": tip["angle_degrees"],
            "red_pixels": tip["red_pixels"],
        })
        readings.append(row)

    if missing:
        decision = {
            "usable": False,
            "reason": "No original pure-red tip evidence in " + ", ".join(missing) + "; calibration stays unproven.",
        }
        return {
            "title": "Needle rail ledger",
            "annotation": [hub.tolist()],
            "statistics": {"standard_photos": len(frames), "red_tips_read": len(frames) - len(missing),
                           "missing_tip_photos": len(missing), "calibration_qualified": 0},
            "readings": readings, "decision": decision,
            "legend": "Each standard photo must show the unique pure-red needle tip on its original detector grid.",
        }, {"main": main, "support": support, "uncertain": np.zeros(shape, dtype=bool)}

    fit = fit_calibration(readings)
    if not fit["calibrated"]:
        decision = {"usable": False, "reason": fit["reason"]}
        return {
            "title": "Needle rail ledger",
            "annotation": [hub.tolist()],
            "statistics": {"standard_photos": len(frames), "red_tips_read": len(frames),
                           "missing_tip_photos": 0, "calibration_qualified": 0},
            "readings": readings, "decision": decision,
            "legend": "One zero bias and one positive gain must cover every ordinary tolerance band.",
        }, {"main": main, "support": support, "uncertain": np.zeros(shape, dtype=bool)}

    bias, gain = fit["zero_bias_ma"], fit["gain_ma_per_degree"]
    for item in readings:
        reading = bias + gain * item["angle_degrees"]
        error = reading - item["applied_ma"]
        item["reading_ma"] = rounded(reading, 5)
        item["error_ma"] = rounded(error, 5)
        item["within_band"] = abs(error) <= item["tolerance_ma"] + 1e-9

    statistics = {
        "standard_photos": len(frames), "red_tips_read": len(frames), "missing_tip_photos": 0,
        "calibration_qualified": 1, "zero_bias_ma": bias, "gain_ma_per_degree": gain,
        "narrow_points_kept": len(fit["narrow_kept"]),
        "narrow_points_downgraded": len(fit["narrow_downgraded"]),
        "largest_abs_error_ma": rounded(max(abs(item["error_ma"]) for item in readings), 5),
    }
    decision = {"usable": True, "reason": fit["reason"]}
    return {
        "title": "Needle rail ledger",
        "annotation": [hub.tolist()],
        "statistics": statistics,
        "readings": readings,
        "calibration": {
            "zero_bias_ma": bias, "gain_ma_per_degree": gain,
            "narrow_kept": fit["narrow_kept"], "narrow_downgraded": fit["narrow_downgraded"],
            "commitments": fit["commitments"], "formula": "reading_ma = zero_bias_ma + gain_ma_per_degree * angle_degrees",
        },
        "guidance": {
            "hub_xy": hub.tolist(), "grid": list(shape),
            "scale_mm": frames[0].metadata.mm_per_pixel,
            "zero_bias_ma": bias, "gain_ma_per_degree": gain,
            "readings": [{k: item[k] for k in ("code", "applied_ma", "tolerance_ma",
                                                "ordinary_tolerance_ma", "precision",
                                                "angle_degrees", "tip_xy")} for item in readings],
        },
        "decision": decision,
        "legend": "Actual coefficients are the single enterable pair covering every standard; narrow work points keep their tight band only when the same pair covers it.",
    }, {"main": main, "support": support, "selection": selection}



def _expected_cell(guide, code):
    for item in guide.get("readings", []):
        if item.get("code") == code:
            return item
    return None


def red_tip_repeat(frame, params):
    """Re-read the original red tip on an independent same-grid repeat photo."""
    if "calibration_finding" not in params:
        raise InputError("Choose the saved needle rail ledger to repeat against.")
    guide = mapping(params["calibration_finding"], "Saved needle rail calibration")
    spacing = value_range(guide.get("scale_mm"), "Saved pixel spacing", .001, 10)
    if guide.get("grid") != list(frame.shape) or abs(spacing / frame.metadata.mm_per_pixel - 1) > .005:
        raise InputError("Use an already aligned repeat with the stored grid and original pixel spacing.")
    hub = np.rint(guide["hub_xy"]).astype(int)
    code = str(params.get("standard_code") or "").strip()
    if not code:
        raise InputError("Choose the applied standard point to repeat.")
    expected = _expected_cell(guide, code)
    if expected is None:
        raise InputError("That standard point is not part of the saved calibration.")

    tip = read_red_tip(frame, hub)
    support = frame.valid
    selection = np.zeros(frame.shape, dtype=bool)
    uncertain = np.zeros(frame.shape, dtype=bool)
    main = np.full(frame.shape, np.nan, dtype=float)

    stored_tip = np.rint(expected["tip_xy"]).astype(int)
    tx, ty = int(stored_tip[0]), int(stored_tip[1])
    if not bool(frame.valid[ty, tx]):
        uncertain[max(0, ty - 2):ty + 3, max(0, tx - 2):tx + 3] = True
    bias = float(guide["zero_bias_ma"])
    gain = float(guide["gain_ma_per_degree"])
    band = float(expected["tolerance_ma"])
    applied = float(expected["applied_ma"])

    if tip is None:
        decision = {
            "usable": False,
            "reason": "Pending evidence: the original red tip cell has no surviving proof on this repeat, so the angle cannot be re-read.",
        }
        result = {
            "title": "Needle repeat check", "annotation": [hub.tolist(), stored_tip.tolist()],
            "statistics": {"standard_code": code, "applied_ma": applied, "promised_tolerance_ma": band,
                           "red_tip_found": 0, "verify": 0, "pending_evidence": 1},
            "repeat": {"code": code, "applied_ma": applied, "promised_tolerance_ma": band,
                       "tip_xy": None, "angle_degrees": None, "reading_ma": None,
                       "error_ma": None, "within_band": None, "status": "pending"},
            "decision": decision,
            "legend": "A missing original tip mark is held pending; it is never treated as a passing repeat.",
        }
        return result, {"main": main, "support": support, "uncertain": uncertain}

    selection |= tip["red_mask"]
    main[tip["red_mask"]] = tip["angle_degrees"]
    reading = bias + gain * tip["angle_degrees"]
    error = reading - applied
    within = abs(error) <= band + 1e-9
    status = "verify" if within else "outside-band"
    decision = {
        "usable": bool(within),
        "reason": (
            "Within the saved tolerance band; the repeat verifies."
            if within else
            f"Actual error {rounded(error, 5)} mA exceeds the promised ±{band:g} mA band; this repeat cannot verify."
        ),
    }
    result = {
        "title": "Needle repeat check", "annotation": [hub.tolist(), tip["tip_xy"]],
        "statistics": {"standard_code": code, "applied_ma": applied, "promised_tolerance_ma": band,
                       "red_tip_found": 1, "verify": int(within), "pending_evidence": 0,
                       "repeat_angle_degrees": tip["angle_degrees"], "repeat_reading_ma": rounded(reading, 5),
                       "repeat_error_ma": rounded(error, 5)},
        "repeat": {"code": code, "applied_ma": applied, "promised_tolerance_ma": band,
                   "tip_xy": tip["tip_xy"], "angle_degrees": tip["angle_degrees"],
                   "reading_ma": rounded(reading, 5), "error_ma": rounded(error, 5),
                   "within_band": bool(within), "status": status},
        "decision": decision,
        "legend": "The angle is re-read from this photo's own red tip and judged against the tolerance stored for that standard point.",
    }
    return result, {"main": main, "support": support, "selection": selection, "uncertain": uncertain}
