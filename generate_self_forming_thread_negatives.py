import cadquery as cq
import math

# Ratios reverse-engineered from the reference M3 model (tip_clearance=0.1mm,
# valley_undercut=0.2mm at D=3mm -> 1/30 and 1/15 of D respectively). Using
# these as *fractions of D* instead of fixed mm values is what makes the
# groove depth actually scale correctly across sizes; the earlier fixed-mm
# defaults only happened to look right at M3 (way too aggressive at M1,
# almost invisible by M12).
TIP_CLEARANCE_RATIO = 1.0 / 30.0
VALLEY_UNDERCUT_RATIO = 1.0 / 15.0

def make_negative(D, tip_clearance=None, valley_undercut=None,
                   lead_in_depth=None, length=None):
    """
    Parametric 'self-forming thread' negative (pilot-hole cutting tool)
    for a nominal metric screw major diameter D (mm).

    Reverse-engineered from the reference M3 model:
        R_main   = D/2 + tip_clearance      circumscribed ("lobe tip") radius
        r_cut    = D/4                      radius of the 3 satellite cutter circles
        R_valley = D/2 - valley_undercut    closest approach to axis (engagement zone)
        offset   = R_valley + r_cut         distance of each cutter-circle center from axis

    tip_clearance and valley_undercut default to fixed *fractions of D*
    (matching the M3 reference exactly), so the groove proportions stay
    self-similar at every size. Pass explicit mm values to override.

    Cross-section = circle(R_main) MINUS three circles(r_cut), centers at
    'offset' from the axis, 120 degrees apart.
    A short plain round lead-in bore (diameter = 2*R_main) sits at the entry.
    """
    if tip_clearance is None:
        tip_clearance = D * TIP_CLEARANCE_RATIO
    if valley_undercut is None:
        valley_undercut = D * VALLEY_UNDERCUT_RATIO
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
    params = dict(D=D, R_main=R_main, r_cut=r_cut, R_valley=R_valley,
                  offset=offset, lead_in_depth=lead_in_depth,
                  thread_len=thread_len, length=length)
    return result, params

SIZES = [1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0]

if __name__ == "__main__":
    import os
    outdir = "/home/claude/out"
    os.makedirs(outdir, exist_ok=True)
    rows = []
    for D in SIZES:
        solid, p = make_negative(D)
        label = f"M{D:g}"
        fname = f"{outdir}/{label}_self_forming_thread_negative.step"
        solid.val().exportStep(fname)
        vol = solid.val().Volume()
        rows.append((label, p, vol, fname))
        print(label, p, "volume=", round(vol,3))
