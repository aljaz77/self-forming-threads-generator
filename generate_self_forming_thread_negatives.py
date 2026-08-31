import cadquery as cq
import math
import numpy as np

# ---------------------------------------------------------------------------
# Standard ISO metric coarse-thread pitch table (ISO 261). Used both as the
# exact pitch for named metric presets, and as the backbone of the continuous
# pitch-estimate curve used for arbitrary/custom diameters.
# ---------------------------------------------------------------------------
METRIC_PITCH_TABLE = {
    1.0: 0.25, 1.1: 0.25, 1.2: 0.25, 1.4: 0.3, 1.6: 0.35, 1.8: 0.35, 2.0: 0.4,
    2.2: 0.45, 2.5: 0.45, 3.0: 0.5, 3.5: 0.6, 4.0: 0.7, 4.5: 0.75, 5.0: 0.8,
    6.0: 1.0, 7.0: 1.0, 8.0: 1.25, 9.0: 1.25, 10.0: 1.5, 11.0: 1.5, 12.0: 1.75,
    14.0: 2.0, 16.0: 2.0, 18.0: 2.5, 20.0: 2.5,
}
_D_NODES = np.array(sorted(METRIC_PITCH_TABLE.keys()))
_P_NODES = np.array([METRIC_PITCH_TABLE[d] for d in _D_NODES])
_LOGD, _LOGP = np.log(_D_NODES), np.log(_P_NODES)

INCH_TO_MM = 25.4


def pitch_estimate(D):
    """Continuous thread-pitch estimate (mm) for an arbitrary major diameter
    D (mm), via piecewise log-log interpolation through the standard ISO
    metric coarse-pitch table. Reproduces every standard size exactly;
    extrapolates past the M1/M20 ends using the boundary segment's slope.

    This exists because pitch does NOT scale linearly with diameter -- the
    pitch/diameter ratio drops from ~0.25 at M1 to ~0.125 at M20. A pilot
    hole's undercut and tip clearance are fundamentally about how much the
    screw thread crest overlaps into the plastic, which is a pitch-driven
    quantity -- so scaling clearances directly off D (instead of off P)
    silently assumes a constant P/D ratio and over-cuts large sizes.
    """
    D = float(D)
    lD = math.log(D)
    if lD < _LOGD[0]:
        slope = (_LOGP[1] - _LOGP[0]) / (_LOGD[1] - _LOGD[0])
        lP = _LOGP[0] + slope * (lD - _LOGD[0])
    elif lD > _LOGD[-1]:
        slope = (_LOGP[-1] - _LOGP[-2]) / (_LOGD[-1] - _LOGD[-2])
        lP = _LOGP[-1] + slope * (lD - _LOGD[-1])
    else:
        lP = float(np.interp(lD, _LOGD, _LOGP))
    return math.exp(lP)


# Ratios reverse-engineered from the reference M3 model, expressed against
# PITCH (not diameter): tip_clearance=0.1mm, valley_undercut=0.2mm at
# P=0.5mm (M3's ISO coarse pitch) -> 0.2xP and 0.4xP respectively.
TIP_CLEARANCE_TO_PITCH = 0.2
VALLEY_UNDERCUT_TO_PITCH = 0.4


def make_negative(D, P=None, tip_clearance=None, valley_undercut=None,
                   lead_in_depth=None, length=None):
    """
    Parametric 'self-forming thread' negative (pilot-hole cutting tool)
    for a nominal metric screw major diameter D (mm).

    Reverse-engineered from the reference M3 model:
        R_main   = D/2 + tip_clearance      circumscribed ("lobe tip") radius
        r_cut    = D/4                      radius of the 3 satellite cutter circles
        R_valley = D/2 - valley_undercut    closest approach to axis (engagement zone)
        offset   = R_valley + r_cut         distance of each cutter-circle center from axis

    tip_clearance and valley_undercut default to fixed fractions of the
    thread PITCH P (0.2xP and 0.4xP, matching the M3 reference exactly),
    not of D -- pitch/diameter isn't constant across standard sizes (it
    runs from ~0.25 at M1 down to ~0.125 at M20), so tying clearance to P
    instead of D keeps groove depth physically proportioned at every size
    instead of over-cutting large diameters. P itself defaults to
    pitch_estimate(D) if not given. Pass explicit P/tip_clearance/
    valley_undercut to override any of this.
    """
    if P is None:
        P = pitch_estimate(D)
    if tip_clearance is None:
        tip_clearance = P * TIP_CLEARANCE_TO_PITCH
    if valley_undercut is None:
        valley_undercut = P * VALLEY_UNDERCUT_TO_PITCH
    if lead_in_depth is None:
        lead_in_depth = D / 3.0
    if length is None:
        length = 5.0 * D

    R_main = D / 2.0 + tip_clearance
    r_cut = D / 4.0
    R_valley = D / 2.0 - valley_undercut
    offset = R_valley + r_cut
    thread_len = length - lead_in_depth
    assert R_valley > 0, f"D={D}: valley radius <= 0, reduce valley_undercut"
    assert thread_len > 0, "length must exceed lead_in_depth"

    lobed = (cq.Workplane("XY").workplane(offset=-lead_in_depth)
             .circle(R_main).extrude(-thread_len))
    for k in range(3):
        ang = math.radians(90 + k * 120)
        cx, cy = offset * math.cos(ang), offset * math.sin(ang)
        cyl = (cq.Workplane("XY").workplane(offset=-lead_in_depth)
               .center(cx, cy).circle(r_cut).extrude(-thread_len))
        lobed = lobed.cut(cyl)

    lead_in = cq.Workplane("XY").circle(R_main).extrude(-lead_in_depth)
    result = lead_in.union(lobed)
    params = dict(D=D, P=P, R_main=R_main, r_cut=r_cut, R_valley=R_valley,
                  offset=offset, tip_clearance=tip_clearance,
                  valley_undercut=valley_undercut, lead_in_depth=lead_in_depth,
                  thread_len=thread_len, length=length)
    return result, params


# Standard ISO metric coarse-thread sizes, each with its exact pitch.
METRIC_SIZES = [(f"M{d:g}", d, p) for d, p in METRIC_PITCH_TABLE.items()]

# Standard Unified Thread Standard (UTS/UNC) major diameters and their exact
# coarse-thread pitch (P = 25.4/TPI). This tool's geometry only depends on
# major diameter and pitch, not the UNC/UNF distinction itself -- so a UNF
# variant of the same nominal size would just use its own (finer) pitch.
IMPERIAL_SIZES = [
    ("#0-80",  0.0600 * INCH_TO_MM, INCH_TO_MM / 80),
    ("#2-56",  0.0860 * INCH_TO_MM, INCH_TO_MM / 56),
    ("#4-40",  0.1120 * INCH_TO_MM, INCH_TO_MM / 40),
    ("#6-32",  0.1380 * INCH_TO_MM, INCH_TO_MM / 32),
    ("#8-32",  0.1640 * INCH_TO_MM, INCH_TO_MM / 32),
    ("#10-24", 0.1900 * INCH_TO_MM, INCH_TO_MM / 24),
    ("1/4-20", 0.2500 * INCH_TO_MM, INCH_TO_MM / 20),
    ("5/16-18", 0.3125 * INCH_TO_MM, INCH_TO_MM / 18),
    ("3/8-16", 0.3750 * INCH_TO_MM, INCH_TO_MM / 16),
    ("7/16-14", 0.4375 * INCH_TO_MM, INCH_TO_MM / 14),
    ("1/2-13", 0.5000 * INCH_TO_MM, INCH_TO_MM / 13),
]

SIZES = METRIC_SIZES + IMPERIAL_SIZES

if __name__ == "__main__":
    import os
    outdir = "/home/claude/out"
    os.makedirs(outdir, exist_ok=True)
    rows = []
    for label, D, P in SIZES:
        solid, p = make_negative(D, P=P)
        safe_label = label.replace("/", "-")
        fname = f"{outdir}/{safe_label}_self_forming_thread_negative.step"
        solid.val().exportStep(fname)
        vol = solid.val().Volume()
        rows.append((label, p, vol, fname))
        print(label, p, "volume=", round(vol, 3))
