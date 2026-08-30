#!/usr/bin/env python3
"""
Self-Forming Thread Negative - interactive designer
=====================================================

A GUI for designing "self-forming thread" pilot-hole cutters (the trilobular
negative shape popularized by Thomas Sanladerer / Tom's 3D). Drag the
sliders to see the cross-section and 3D shape update live, then hit
"Export STEP..." to save a real, watertight STEP solid built with CadQuery.

Geometry (reverse-engineered from the reference M3 model, see chat writeup):
    R_main   = D/2 + tip_clearance      circumscribed "lobe tip" radius
    r_cut    = D/4                      radius of the 3 satellite cutter circles
    R_valley = D/2 - valley_undercut    closest approach to axis (engagement zone)
    offset   = R_valley + r_cut         distance of each cutter-circle center from axis
Cross-section = circle(R_main) MINUS three circles(r_cut) at 'offset' from the
axis, 120 degrees apart. A plain round lead-in bore (diameter = 2*R_main) sits
at the entry so the screw tip can start straight before it hits the lobes.

Dependencies:
    pip install cadquery matplotlib numpy --break-system-packages
    (tkinter ships with most Python installs; on Debian/Ubuntu you may need
     `sudo apt install python3-tk` if "import tkinter" fails)

Run:
    python3 self_forming_thread_gui.py
"""

import math
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3d projection)

INCH_TO_MM = 25.4

# Standard ISO metric coarse-thread major diameters (fills in gaps like M7,
# M9, M11, M14... vs just the "common" subset).
METRIC_SIZES = [
    ("M1", 1.0), ("M1.1", 1.1), ("M1.2", 1.2), ("M1.4", 1.4), ("M1.6", 1.6),
    ("M1.8", 1.8), ("M2", 2.0), ("M2.2", 2.2), ("M2.5", 2.5), ("M3", 3.0),
    ("M3.5", 3.5), ("M4", 4.0), ("M4.5", 4.5), ("M5", 5.0), ("M6", 6.0),
    ("M7", 7.0), ("M8", 8.0), ("M9", 9.0), ("M10", 10.0), ("M11", 11.0),
    ("M12", 12.0), ("M14", 14.0), ("M16", 16.0), ("M18", 18.0), ("M20", 20.0),
]

# Standard Unified Thread Standard (UTS/UNC-UNF, "imperial") major diameters.
# NOTE: this tool's geometry only depends on major diameter D, not thread
# pitch/TPI -- so e.g. "#10-24 UNC" and "#10-32 UNF" share the same major
# diameter and would produce an IDENTICAL negative. Each entry is labeled
# with its common UNC (coarse) designation; the D value is what drives it.
IMPERIAL_SIZES = [
    ("#0-80", 0.0600 * INCH_TO_MM),
    ("#2-56", 0.0860 * INCH_TO_MM),
    ("#4-40", 0.1120 * INCH_TO_MM),
    ("#6-32", 0.1380 * INCH_TO_MM),
    ("#8-32", 0.1640 * INCH_TO_MM),
    ("#10-24", 0.1900 * INCH_TO_MM),
    ("1/4-20", 0.2500 * INCH_TO_MM),
    ("5/16-18", 0.3125 * INCH_TO_MM),
    ("3/8-16", 0.3750 * INCH_TO_MM),
    ("7/16-14", 0.4375 * INCH_TO_MM),
    ("1/2-13", 0.5000 * INCH_TO_MM),
]

# Ordered (label, D) list used to populate the preset dropdown, with a
# "----" separator between the metric and imperial groups (selecting the
# separator is a no-op -- see _on_preset).
SEPARATOR = "---- inch (UTS) ----"
PRESET_LIST = METRIC_SIZES + [(SEPARATOR, None)] + IMPERIAL_SIZES
PRESET_LOOKUP = {label: D for label, D in PRESET_LIST if D is not None}

# Ratios reverse-engineered from the reference M3 model (tip_clearance=0.1mm,
# valley_undercut=0.2mm at D=3mm). Used as fractions of D so groove depth
# stays proportional across sizes instead of using the same fixed mm value
# for an M1 and an M12 (which was the bug: way too deep at M1, way too
# shallow at M12).
TIP_CLEARANCE_RATIO = 1.0 / 30.0
VALLEY_UNDERCUT_RATIO = 1.0 / 15.0


# ---------------------------------------------------------------------------
# Pure geometry helpers (no GUI, no CAD kernel needed) -- used for the preview
# ---------------------------------------------------------------------------

def compute_params(D, tip_clearance, valley_undercut, lead_in_depth, length):
    R_main = D / 2.0 + tip_clearance
    r_cut = D / 4.0
    R_valley = D / 2.0 - valley_undercut
    offset = R_valley + r_cut
    thread_len = length - lead_in_depth
    return dict(D=D, tip_clearance=tip_clearance, valley_undercut=valley_undercut,
                R_main=R_main, r_cut=r_cut, R_valley=R_valley, offset=offset,
                lead_in_depth=lead_in_depth, thread_len=thread_len, length=length)


def profile_polyline(R_main, r_cut, offset, n_per_arc=32):
    """Closed polyline (list of (x, y)) tracing the flower-shaped cross
    section: circle(R_main) minus three circles(r_cut) at 'offset' from the
    origin, 120 degrees apart. Exact analytic arcs, just densely sampled."""
    thetas = [math.radians(90 + k * 120) for k in range(3)]
    centers = [(offset * math.cos(t), offset * math.sin(t)) for t in thetas]

    d = offset
    a = (R_main ** 2 - r_cut ** 2 + d ** 2) / (2 * d)
    h = math.sqrt(max(R_main ** 2 - a ** 2, 0.0))
    phi = math.atan2(h, a)  # half-angle (from origin) subtended by each cutter's bite

    def lerp_angle(a0, a1, n):
        return [a0 + (a1 - a0) * k / (n - 1) for k in range(n)]

    def norm(ang):
        while ang < 0:
            ang += 2 * math.pi
        while ang >= 2 * math.pi:
            ang -= 2 * math.pi
        return ang

    pts = []
    order = sorted(range(3), key=lambda i: thetas[i])
    for idx in range(3):
        i = order[idx]
        i_next = order[(idx + 1) % 3]
        t_i, t_next = thetas[i], thetas[i_next]
        while t_next <= t_i:
            t_next += 2 * math.pi

        B_i = t_i + phi        # end of previous cutter's arc
        A_next = t_next - phi  # start of next cutter's arc

        # convex lobe arc: main circle from B_i to A_next
        for s in lerp_angle(B_i, A_next, n_per_arc):
            pts.append((R_main * math.cos(s), R_main * math.sin(s)))

        # concave valley arc: next cutter's circle, from A_next to (t_next+phi),
        # swept through the valley-bottom point (closest approach to the axis)
        t_cut = thetas[i_next]
        cx, cy = centers[i_next]
        B_next_ang = t_cut + phi
        Ax, Ay = R_main * math.cos(A_next), R_main * math.sin(A_next)
        Bx, By = R_main * math.cos(B_next_ang), R_main * math.sin(B_next_ang)
        ang_A = math.atan2(Ay - cy, Ax - cx)
        ang_B = math.atan2(By - cy, Bx - cx)
        target = norm(t_cut + math.pi)  # valley bottom, as seen from the cutter center
        ang_A_n, ang_B_n = norm(ang_A), norm(ang_B)
        fwd = norm(ang_B_n - ang_A_n)
        contains_fwd = norm(target - ang_A_n) <= fwd + 1e-9
        if contains_fwd:
            sweep = lerp_angle(ang_A, ang_A + fwd, n_per_arc)
        else:
            back = 2 * math.pi - fwd
            sweep = lerp_angle(ang_A, ang_A - back, n_per_arc)
        for s in sweep:
            pts.append((cx + r_cut * math.cos(s), cy + r_cut * math.sin(s)))
    return pts


def circle_points(r, n=64):
    return [(r * math.cos(t), r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, n)]


# ---------------------------------------------------------------------------
# CadQuery solid builder (only imported/used when the user actually exports,
# so the GUI still opens even if cadquery isn't installed -- you just can't
# export until it is)
# ---------------------------------------------------------------------------

def build_solid(params):
    import cadquery as cq  # local import: heavy, only needed for export

    D = params["D"]
    R_main, r_cut = params["R_main"], params["r_cut"]
    offset = params["offset"]
    lead_in_depth, thread_len = params["lead_in_depth"], params["thread_len"]

    lobed = (cq.Workplane("XY").workplane(offset=-lead_in_depth)
             .circle(R_main).extrude(-thread_len))
    for k in range(3):
        ang = math.radians(90 + k * 120)
        cx, cy = offset * math.cos(ang), offset * math.sin(ang)
        cyl = (cq.Workplane("XY").workplane(offset=-lead_in_depth)
               .center(cx, cy).circle(r_cut).extrude(-thread_len))
        lobed = lobed.cut(cyl)

    lead_in = cq.Workplane("XY").circle(R_main).extrude(-lead_in_depth)
    return lead_in.union(lobed)


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

class App:
    def __init__(self, root):
        self.root = root
        root.title("Self-Forming Thread Negative - Designer")
        root.geometry("1150x720")

        self.D = tk.DoubleVar(value=3.0)
        self.tip_clearance = tk.DoubleVar(value=0.1)
        self.valley_undercut = tk.DoubleVar(value=0.2)
        self.lead_in_depth = tk.DoubleVar(value=1.0)
        self.length = tk.DoubleVar(value=15.0)
        self.link_defaults = tk.BooleanVar(value=True)  # auto lead-in=D/3, length=5D

        self._build_layout()
        self._redraw()

    # -- layout -------------------------------------------------------
    def _build_layout(self):
        left = ttk.Frame(self.root, padding=10)
        left.pack(side=tk.LEFT, fill=tk.Y)

        right = ttk.Frame(self.root, padding=10)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        ttk.Label(left, text="Preset size", font=("", 11, "bold")).pack(anchor="w")
        preset = ttk.Combobox(
            left, state="readonly",
            values=[label for label, _ in PRESET_LIST] + ["Custom"])
        preset.current([label for label, _ in PRESET_LIST].index("M3"))
        preset.pack(fill=tk.X, pady=(0, 10))
        preset.bind("<<ComboboxSelected>>", self._on_preset)
        self.preset_box = preset

        ttk.Checkbutton(left, text="Auto-scale clearances, lead-in && length with D",
                         variable=self.link_defaults,
                         command=self._apply_linked_defaults).pack(anchor="w", pady=(0, 10))

        self._slider(left, "Major diameter D (mm)", self.D, 0.6, 16.0, 0.05,
                     on_change=self._on_D_change)
        self._slider(left, "Tip clearance (mm)", self.tip_clearance, 0.0, 0.5, 0.01)
        self._slider(left, "Valley undercut (mm)", self.valley_undercut, 0.0, 1.0, 0.01)
        ttk.Label(left, text="(clearance sliders above auto-scale with D "
                              "while the box above is checked; drag one "
                              "manually to override for the current size)",
                   font=("", 8), foreground="#666666",
                   wraplength=260, justify="left").pack(anchor="w", pady=(0, 6))
        self._slider(left, "Lead-in depth (mm)", self.lead_in_depth, 0.0, 10.0, 0.05)
        self._slider(left, "Total length (mm)", self.length, 1.0, 100.0, 0.5)

        ttk.Separator(left).pack(fill=tk.X, pady=10)

        self.spec_text = tk.Text(left, width=34, height=10, font=("Courier", 10))
        self.spec_text.pack(fill=tk.X)
        self.spec_text.configure(state="disabled")

        ttk.Separator(left).pack(fill=tk.X, pady=10)
        export_row = ttk.Frame(left)
        export_row.pack(fill=tk.X)
        ttk.Button(export_row, text="Export STEP...",
                   command=lambda: self._export_as("step")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3))
        ttk.Button(export_row, text="Export STL...",
                   command=lambda: self._export_as("stl")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=3)
        ttk.Button(export_row, text="Export 3MF...",
                   command=lambda: self._export_as("3mf")).pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(3, 0))
        self.status = ttk.Label(left, text="", foreground="#0a7a0a")
        self.status.pack(anchor="w", pady=(6, 0))

        # matplotlib figure: cross-section (left) + 3D preview (right)
        self.fig = Figure(figsize=(8, 6), dpi=100)
        self.ax2d = self.fig.add_subplot(1, 2, 1)
        self.ax3d = self.fig.add_subplot(1, 2, 2, projection="3d")
        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _slider(self, parent, label, var, lo, hi, step, on_change=None):
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.X, pady=4)
        top = ttk.Frame(frame)
        top.pack(fill=tk.X)
        ttk.Label(top, text=label).pack(side=tk.LEFT)
        val_lbl = ttk.Label(top, text=f"{var.get():.3f}")
        val_lbl.pack(side=tk.RIGHT)

        def cb(_evt=None):
            val_lbl.config(text=f"{var.get():.3f}")
            if on_change:
                on_change()
            else:
                self.link_defaults.set(False)  # manual override of a dependent field
            self._redraw()

        s = ttk.Scale(frame, from_=lo, to=hi, orient=tk.HORIZONTAL, variable=var,
                       command=cb)
        s.pack(fill=tk.X)
        return s

    # -- event handlers -------------------------------------------------
    def _on_preset(self, _evt=None):
        val = self.preset_box.get()
        if val == "Custom" or val == SEPARATOR:
            return
        D = PRESET_LOOKUP[val]
        self.D.set(D)
        self._apply_linked_defaults()
        self._redraw()

    def _on_D_change(self):
        if self.link_defaults.get():
            self._apply_linked_defaults()
        self._redraw()

    def _apply_linked_defaults(self):
        if self.link_defaults.get():
            D = self.D.get()
            self.tip_clearance.set(round(D * TIP_CLEARANCE_RATIO, 4))
            self.valley_undercut.set(round(D * VALLEY_UNDERCUT_RATIO, 4))
            self.lead_in_depth.set(round(D / 3.0, 3))
            self.length.set(round(5.0 * D, 3))
        self._redraw()

    # -- drawing -------------------------------------------------------
    def _redraw(self):
        D = self.D.get()
        tc = self.tip_clearance.get()
        vu = self.valley_undercut.get()
        lid = self.lead_in_depth.get()
        length = self.length.get()

        if vu >= D / 2.0:
            self.status.config(text="Valley undercut too large for this D!", foreground="#b00000")
            return
        if lid >= length:
            self.status.config(text="Lead-in depth must be less than total length!", foreground="#b00000")
            return
        self.status.config(text="")

        p = compute_params(D, tc, vu, lid, length)
        self._show_spec(p)

        # 2D cross-section
        self.ax2d.clear()
        prof = profile_polyline(p["R_main"], p["r_cut"], p["offset"])
        xs, ys = zip(*(prof + [prof[0]]))
        self.ax2d.plot(xs, ys, color="#2060c0", linewidth=2)
        self.ax2d.fill(xs, ys, color="#2060c0", alpha=0.15)
        rc = circle_points(p["R_main"], 100)
        rcx, rcy = zip(*rc)
        self.ax2d.plot(rcx, rcy, color="#aaaaaa", linestyle="--", linewidth=1)
        self.ax2d.set_aspect("equal")
        m = p["R_main"] * 1.3
        self.ax2d.set_xlim(-m, m)
        self.ax2d.set_ylim(-m, m)
        label = self.preset_box.get()
        title_tag = label if label not in ("Custom", SEPARATOR) else f"D={D:g}mm"
        self.ax2d.set_title(f"Thread-forming cross-section ({title_tag})")

        # 3D preview
        self.ax3d.clear()
        prof_arr = np.array(prof + [prof[0]])
        n = len(prof_arr)
        z_top = 0.0
        z_mid = -lid
        z_bot = -length

        lead_circle = np.array(circle_points(p["R_main"], n))

        def wall(ring_xy, z0, z1, color, alpha):
            X = np.array([ring_xy[:, 0], ring_xy[:, 0]])
            Y = np.array([ring_xy[:, 1], ring_xy[:, 1]])
            Z = np.array([[z0] * len(ring_xy), [z1] * len(ring_xy)])
            self.ax3d.plot_surface(X, Y, Z, color=color, alpha=alpha, linewidth=0,
                                    antialiased=True, shade=True)

        wall(lead_circle, z_top, z_mid, "#2060c0", 0.35)
        wall(prof_arr, z_mid, z_bot, "#2060c0", 0.35)

        self.ax3d.plot(lead_circle[:, 0], lead_circle[:, 1], z_top, color="#123", linewidth=1)
        self.ax3d.plot(lead_circle[:, 0], lead_circle[:, 1], z_mid, color="#123", linewidth=1)
        self.ax3d.plot(prof_arr[:, 0], prof_arr[:, 1], z_bot, color="#123", linewidth=1)

        m3 = p["R_main"] * 1.4
        self.ax3d.set_xlim(-m3, m3)
        self.ax3d.set_ylim(-m3, m3)
        self.ax3d.set_zlim(-length, 0)
        self.ax3d.set_box_aspect((1, 1, max(length / (2 * m3), 1)))
        self.ax3d.set_title("3D preview (approximate)")
        self.ax3d.view_init(elev=18, azim=-60)

        self.canvas.draw_idle()

    def _show_spec(self, p):
        self.spec_text.configure(state="normal")
        self.spec_text.delete("1.0", tk.END)
        lines = [
            f"D            = {p['D']:.3f} mm",
            f"R_main (tip) = {p['R_main']:.3f} mm  (Ø{2*p['R_main']:.3f})",
            f"r_cut        = {p['r_cut']:.3f} mm  (Ø{2*p['r_cut']:.3f})",
            f"R_valley     = {p['R_valley']:.3f} mm  (Ø{2*p['R_valley']:.3f})",
            f"cutter offset= {p['offset']:.3f} mm",
            f"lead-in depth= {p['lead_in_depth']:.3f} mm",
            f"thread length= {p['thread_len']:.3f} mm",
            f"total length = {p['length']:.3f} mm",
        ]
        self.spec_text.insert(tk.END, "\n".join(lines))
        self.spec_text.configure(state="disabled")

    # -- export ----------------------------------------------------------
    FORMATS = {
        "step": dict(ext=".step", filetypes=[("STEP files", "*.step *.stp"), ("All files", "*.*")]),
        "stl":  dict(ext=".stl",  filetypes=[("STL files", "*.stl"), ("All files", "*.*")]),
        "3mf":  dict(ext=".3mf",  filetypes=[("3MF files", "*.3mf"), ("All files", "*.*")]),
    }

    def _export_as(self, fmt):
        D = self.D.get()
        try:
            p = compute_params(D, self.tip_clearance.get(), self.valley_undercut.get(),
                                self.lead_in_depth.get(), self.length.get())
            solid = build_solid(p)
        except ImportError:
            messagebox.showerror(
                "CadQuery not installed",
                "Export needs CadQuery.\n\nInstall it with:\n"
                "pip install cadquery --break-system-packages")
            return
        except Exception as e:
            messagebox.showerror("Error building solid", str(e))
            return

        info = self.FORMATS[fmt]
        label = self.preset_box.get()
        base = label.replace('/', '-') if label not in ("Custom", SEPARATOR) else f"D{D:.3f}mm"
        default_name = f"{base}_self_forming_thread_negative{info['ext']}"
        path = filedialog.asksaveasfilename(
            defaultextension=info["ext"],
            initialfile=default_name,
            filetypes=info["filetypes"])
        if not path:
            return
        try:
            if fmt == "step":
                solid.val().exportStep(path)
            elif fmt == "stl":
                # tolerance/angularTolerance control mesh fineness for the
                # curved lobe/valley surfaces -- 0.01mm / 0.1deg is plenty
                # for FDM/resin printing while keeping file size reasonable.
                solid.val().exportStl(path, tolerance=0.01, angularTolerance=0.1)
            elif fmt == "3mf":
                import cadquery as cq
                cq.exporters.export(solid, path, tolerance=0.01, angularTolerance=0.1)
        except Exception as e:
            messagebox.showerror("Export failed", str(e))
            return
        self.status.config(text=f"Saved: {path}", foreground="#0a7a0a")


def main():
    root = tk.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
