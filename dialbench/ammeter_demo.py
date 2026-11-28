"""Synthetic current-standard photographs of an old pointer milliammeter.

Every capture shares the same original hub.  The moving needle carries one
small pure-red tip mark inside the upper-right reading arc; the angle of that
mark is the physical needle angle (0 degrees to the right, 90 degrees up).
Calibration ("dial-face") frames carry the mark.  Independent repeat frames
re-photograph the same grid and may lack detector support at the original tip
cell so the repeat tool can demonstrate the pending-evidence state.
"""
from datetime import datetime, timedelta, timezone

import numpy as np

from .frame import Frame, Scene


AMMETER_SOURCE = "dialbench-native-ammeter-a7-v1"
AMMETER_LABEL = "A-7 · Pointer milliammeter calibration"
WIDTH, HEIGHT = 466, 288
HUB = (232, 153)
READING_RADIUS = 96.0
NEEDLE_LENGTH = 99.0

# Ground-truth physical mapping used by the procedural fixture:
# applied current (mA) = offset + gain * needle angle (degrees).
TRUE_OFFSET = -4.0
TRUE_GAIN = 0.25

# Standard-current calibration points with the tolerances the bench fills in.
# The last two are the high-precision work points with narrower bands.
STANDARDS = (
    {"code": "S1", "applied_ma": 5.0, "tolerance_ma": 0.60, "ordinary_tolerance_ma": 0.60, "precision": "standard"},
    {"code": "S2", "applied_ma": 10.0, "tolerance_ma": 0.60, "ordinary_tolerance_ma": 0.60, "precision": "standard"},
    {"code": "S3", "applied_ma": 15.0, "tolerance_ma": 0.60, "ordinary_tolerance_ma": 0.60, "precision": "standard"},
    {"code": "P1", "applied_ma": 8.0, "tolerance_ma": 0.22, "ordinary_tolerance_ma": 0.60, "precision": "narrow"},
    {"code": "P2", "applied_ma": 13.0, "tolerance_ma": 0.22, "ordinary_tolerance_ma": 0.60, "precision": "narrow"},
)

# Independent repeat captures for the repeat-check workflow:
# kind: "aligned" (same cell, independent photo), "missing" (tip cell has no
# original detector support) and "drifted" (same nominal standard, needle moved
# outside the promised narrow/standard band).
REPEATS = (
    {"code": "R1", "applied_ma": 8.0, "angle_shift": 0.0, "kind": "aligned"},
    {"code": "R2", "applied_ma": 13.0, "angle_shift": 0.0, "kind": "missing"},
    {"code": "R3", "applied_ma": 5.0, "angle_shift": 6.0, "kind": "drifted"},
)


def angle_for_current(applied_ma):
    return (applied_ma - TRUE_OFFSET) / TRUE_GAIN


def tip_for_angle(angle_deg):
    radians = np.radians(angle_deg)
    x = HUB[0] + NEEDLE_LENGTH * np.cos(radians)
    y = HUB[1] - NEEDLE_LENGTH * np.sin(radians)
    return int(round(x)), int(round(y))


def _base_dial(rng):
    y, x = np.indices((HEIGHT, WIDTH))
    dx, dy = x - HUB[0], y - HUB[1]
    radius = np.hypot(dx, dy)
    picture = np.zeros((HEIGHT, WIDTH), dtype=float) + 104
    picture[radius <= 117] = 228
    picture[(radius > 113) & (radius <= 117)] = 82
    picture[(radius > 116) & (radius <= 121)] = 53
    picture += rng.normal(0, 1.1, size=picture.shape)
    channels = np.stack([picture * 1.01, picture, picture * 0.975], axis=-1)
    return np.rint(np.clip(channels, 0, 255)).astype(np.uint8)


def _draw_needle(image, angle_deg, *, red_tip):
    radians = np.radians(angle_deg)
    ux, uy = np.cos(radians), -np.sin(radians)
    tip = (HUB[0] + NEEDLE_LENGTH * ux, HUB[1] + NEEDLE_LENGTH * uy)
    yy, xx = np.mgrid[0:HEIGHT, 0:WIDTH]
    tangent = (xx - HUB[0]) * ux + (yy - HUB[1]) * uy
    normal = np.abs((xx - HUB[0]) * (-uy) + (yy - HUB[1]) * ux)
    shaft = (tangent >= 0) & (tangent <= NEEDLE_LENGTH - 4) & (normal < 2.2)
    image[shaft] = (84, 86, 90)
    hub_disc = np.hypot(xx - HUB[0], yy - HUB[1]) <= 8
    image[hub_disc] = (67, 69, 73)
    if red_tip:
        tx, ty = int(round(tip[0])), int(round(tip[1]))
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx * dx + dy * dy <= 1:
                    image[ty + dy, tx + dx] = (237, 24, 36)


def render_ammeter(index, angle_deg, *, red_tip, missing_tip=False):
    rng = np.random.default_rng(771 + index)
    image = _base_dial(rng)
    _draw_needle(image, angle_deg, red_tip=red_tip)
    native = np.ones((HEIGHT, WIDTH), dtype=bool)
    if missing_tip:
        tx, ty = tip_for_angle(angle_deg)
        native[ty - 2:ty + 3, tx - 2:tx + 3] = False
    return image, native


def _scene(name, kind, at, notes):
    return Scene.read({
        "name": name, "captured_at": at.isoformat(),
        "orientation": "upright", "light_mode": "reflected",
        "instrument": "Pointer milliammeter A-7",
        "specimen_kind": "dial-face" if kind == "standard" else "dial-repeat",
        "specimen_part": "dial-window", "mm_per_pixel": .02,
        "notes": notes,
    }, synthetic=True)


def ammeter_frames():
    at = datetime(2026, 11, 28, 5, 40, tzinfo=timezone.utc)
    frames = []
    for index, standard in enumerate(STANDARDS):
        angle = angle_for_current(standard["applied_ma"])
        image, native = render_ammeter(index, angle, red_tip=True)
        name = "A-7 · Standard %s · %.2f mA" % (standard["code"], standard["applied_ma"])
        notes = "Pure-red needle tip at %.3f degrees; allowed band %.2f mA (%s precision)." % (
            angle, standard["tolerance_ma"], standard["precision"])
        frames.append(Frame(image, native, _scene(name, "standard", at + timedelta(minutes=6 * index), notes)))
    for offset, repeat in enumerate(REPEATS):
        angle = angle_for_current(repeat["applied_ma"]) + repeat["angle_shift"]
        missing = repeat["kind"] == "missing"
        image, native = render_ammeter(len(STANDARDS) + offset, angle, red_tip=True, missing_tip=missing)
        name = "A-7 · Repeat %s · %.2f mA" % (repeat["code"], repeat["applied_ma"])
        notes = "Independent same-grid repeat of standard %.2f mA." % repeat["applied_ma"]
        if missing:
            notes += " Original tip cell lacks detector support."
        if repeat["angle_shift"]:
            notes += " Needle moved by %.1f degrees versus the standard photo." % repeat["angle_shift"]
        frames.append(Frame(image, native, _scene(name, "repeat", at + timedelta(minutes=6 * (len(STANDARDS) + offset)), notes)))
    return frames
