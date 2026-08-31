#!/usr/bin/env python3
"""
Self-Forming Thread Negative - interactive designer
=====================================================

A GUI for designing "self-forming thread" pilot-hole cutters (the trilobular
negative shape popularized by Thomas Sanladerer / Tom's 3D). Drag the
sliders to see the cross-section and 3D shape update live, then hit
"Export STEP/STL/3MF..." to save a real, watertight solid built with
CadQuery.

Geometry (reverse-engineered from the reference M3 model, see chat writeup):
    R_main   = D/2 + tip_clearance      circumscribed "lobe tip" radius
    r_cut    = D/4                      radius of the 3 satellite cutter circles
    R_valley = D/2 - valley_undercut    closest approach to axis (engagement zone)
    offset   = R_valley + r_cut         distance of each cutter-circle center from axis
Cross-section = circle(R_main) MINUS three circles(r_cut) at 'offset' from the
axis, 120 degrees apart. A plain round lead-in bore (diameter = 2*R_main) sits
at the entry so the screw tip can start straight before it hits the lobes.

tip_clearance and valley_undercut default to fractions of the thread PITCH
(0.2xP and 0.4xP, matching the M3 reference exactly) rather than fractions of
diameter D -- pitch/diameter isn't constant across standard screw sizes (it
runs from ~0.25 at M1 down to ~0.125 at M20), so tying clearance to diameter
alone over-cuts large sizes. See pitch_estimate() below.

Presets are stored in a JSON file next to this script
(self_forming_thread_presets.json), editable at runtime via the "Manage
Presets..." button: new/duplicate/rename/delete, and import/export (single
preset or the whole list) as JSON.

Dependencies:
    pip install cadquery matplotlib numpy --break-system-packages
    (tkinter ships with most Python installs; on Debian/Ubuntu you may need
     `sudo apt install python3-tk` if "import tkinter" fails)

Run:
    python3 self_forming_thread_gui.py
"""

import json
import math
import os
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3d projection)

INCH_TO_MM = 25.4

# ---------------------------------------------------------------------------
# Standard ISO metric coarse-thread pitch table (ISO 261) -- exact pitch for
# named metric presets, and the backbone of the continuous pitch-estimate
# curve used for arbitrary/custom diameters.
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

# Standard UTS/UNC major diameters and exact coarse pitch (P = 25.4/TPI).
IMPERIAL_TABLE = [
    ("#0-80", 0.0600 * INCH_TO_MM, INCH_TO_MM / 80),
    ("#2-56", 0.0860 * INCH_TO_MM, INCH_TO_MM / 56),
    ("#4-40", 0.1120 * INCH_TO_MM, INCH_TO_MM / 40),
    ("#6-32", 0.1380 * INCH_TO_MM, INCH_TO_MM / 32),
    ("#8-32", 0.1640 * INCH_TO_MM, INCH_TO_MM / 32),
    ("#10-24", 0.1900 * INCH_TO_MM, INCH_TO_MM / 24),
    ("1/4-20", 0.2500 * INCH_TO_MM, INCH_TO_MM / 20),
    ("5/16-18", 0.3125 * INCH_TO_MM, INCH_TO_MM / 18),
    ("3/8-16", 0.3750 * INCH_TO_MM, INCH_TO_MM / 16),
    ("7/16-14", 0.4375 * INCH_TO_MM, INCH_TO_MM / 14),
    ("1/2-13", 0.5000 * INCH_TO_MM, INCH_TO_MM / 13),
]

# Ratios reverse-engineered from the reference M3 model, expressed against
# PITCH: tip_clearance=0.1mm, valley_undercut=0.2mm at P=0.5mm (M3's ISO
# coarse pitch) -> 0.2xP and 0.4xP.
TIP_CLEARANCE_TO_PITCH = 0.2
VALLEY_UNDERCUT_TO_PITCH = 0.4

PRESETS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "self_forming_thread_presets.json")
GROUP_ORDER = ["Metric", "Imperial (UTS)", "Custom"]


def pitch_estimate(D):
    """Continuous thread-pitch estimate (mm) for an arbitrary major diameter
    D (mm), via piecewise log-log interpolation through the standard ISO
    metric coarse-pitch table. Reproduces every standard size exactly;
    extrapolates past the M1/M20 ends using the boundary segment's slope.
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


def defaults_for(D, P):
    tip_clearance = P * TIP_CLEARANCE_TO_PITCH
    valley_undercut = P * VALLEY_UNDERCUT_TO_PITCH
    lead_in_depth = D / 3.0
    length = 5.0 * D
    return tip_clearance, valley_undercut, lead_in_depth, length


def build_default_presets():
    presets = []
    for D, P in METRIC_PITCH_TABLE.items():
        tc, vu, lid, length = defaults_for(D, P)
        presets.append(dict(label=f"M{D:g}", group="Metric", D=D, P=P,
                             tip_clearance=round(tc, 5), valley_undercut=round(vu, 5),
                             lead_in_depth=round(lid, 4), length=round(length, 4)))
    for label, D, P in IMPERIAL_TABLE:
        tc, vu, lid, length = defaults_for(D, P)
        presets.append(dict(label=label, group="Imperial (UTS)", D=D, P=P,
                             tip_clearance=round(tc, 5), valley_undercut=round(vu, 5),
                             lead_in_depth=round(lid, 4), length=round(length, 4)))
    return presets


def load_presets():
    if os.path.exists(PRESETS_FILE):
        try:
            with open(PRESETS_FILE, "r") as f:
                data = json.load(f)
            if isinstance(data, list) and data:
                return data
        except Exception:
            pass
    presets = build_default_presets()
    save_presets(presets)
    return presets


def save_presets(presets):
    try:
        with open(PRESETS_FILE, "w") as f:
            json.dump(presets, f, indent=2)
    except Exception:
        pass  # non-fatal -- GUI still works, just won't persist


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
# Preset manager dialog
# ---------------------------------------------------------------------------

class PresetManager(tk.Toplevel):
    COLS = ("label", "group", "D", "P", "tip_clearance", "valley_undercut",
            "lead_in_depth", "length")
    HEADS = ("Label", "Group", "D (mm)", "Pitch (mm)", "Tip clr (mm)",
             "Undercut (mm)", "Lead-in (mm)", "Length (mm)")

    def __init__(self, app):
        super().__init__(app.root)
        self.app = app
        self.title("Manage Presets")
        self.geometry("900x460")

        tree_frame = ttk.Frame(self, padding=8)
        tree_frame.pack(fill=tk.BOTH, expand=True)

        self.tree = ttk.Treeview(tree_frame, columns=self.COLS, show="headings",
                                  selectmode="extended")
        for c, h in zip(self.COLS, self.HEADS):
            self.tree.heading(c, text=h)
            self.tree.column(c, width=100 if c != "label" else 130, anchor="center")
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        sb = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.tree.yview)
        sb.pack(side=tk.LEFT, fill=tk.Y)
        self.tree.configure(yscrollcommand=sb.set)

        btns = ttk.Frame(self, padding=(8, 0, 8, 8))
        btns.pack(fill=tk.X)
        ttk.Button(btns, text="Load selected", command=self._load).pack(side=tk.LEFT, padx=2)
        ttk.Button(btns, text="New from current", command=self._new_from_current).pack(side=tk.LEFT, padx=2)
        ttk.Button(btns, text="Duplicate", command=self._duplicate).pack(side=tk.LEFT, padx=2)
        ttk.Button(btns, text="Rename", command=self._rename).pack(side=tk.LEFT, padx=2)
        ttk.Button(btns, text="Delete", command=self._delete).pack(side=tk.LEFT, padx=2)
        ttk.Separator(btns, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=6)
        ttk.Button(btns, text="Import...", command=self._import).pack(side=tk.LEFT, padx=2)
        ttk.Button(btns, text="Export selected...", command=lambda: self._export(selected_only=True)).pack(side=tk.LEFT, padx=2)
        ttk.Button(btns, text="Export all...", command=lambda: self._export(selected_only=False)).pack(side=tk.LEFT, padx=2)
        ttk.Button(btns, text="Close", command=self.destroy).pack(side=tk.RIGHT, padx=2)

        self._refresh()

    # -- helpers ----------------------------------------------------------
    def _refresh(self, select_label=None):
        self.tree.delete(*self.tree.get_children())
        presets_sorted = sorted(
            self.app.presets,
            key=lambda p: (GROUP_ORDER.index(p["group"]) if p["group"] in GROUP_ORDER else 99, p["D"]))
        for p in presets_sorted:
            iid = p["label"]
            self.tree.insert("", tk.END, iid=iid, values=(
                p["label"], p["group"], f"{p['D']:.3f}", f"{p['P']:.4f}",
                f"{p['tip_clearance']:.4f}", f"{p['valley_undercut']:.4f}",
                f"{p['lead_in_depth']:.3f}", f"{p['length']:.3f}"))
        if select_label and self.tree.exists(select_label):
            self.tree.selection_set(select_label)
            self.tree.see(select_label)
        self.app.refresh_preset_combo()

    def _selected_labels(self):
        return list(self.tree.selection())

    def _selected_one(self):
        sel = self._selected_labels()
        if not sel:
            messagebox.showinfo("No selection", "Select a preset first.")
            return None
        return sel[0]

    def _find(self, label):
        for p in self.app.presets:
            if p["label"] == label:
                return p
        return None

    def _unique_label(self, base):
        existing = {p["label"] for p in self.app.presets}
        if base not in existing:
            return base
        i = 2
        while f"{base} ({i})" in existing:
            i += 1
        return f"{base} ({i})"

    # -- actions ------------------------------------------------------
    def _load(self):
        label = self._selected_one()
        if not label:
            return
        self.app.apply_preset(self._find(label))

    def _new_from_current(self):
        name = simpledialog.askstring("New preset", "Name for this preset:", parent=self)
        if not name:
            return
        name = self._unique_label(name)
        D = self.app.D.get()
        p = dict(label=name, group="Custom", D=D, P=pitch_estimate(D),
                  tip_clearance=round(self.app.tip_clearance.get(), 5),
                  valley_undercut=round(self.app.valley_undercut.get(), 5),
                  lead_in_depth=round(self.app.lead_in_depth.get(), 4),
                  length=round(self.app.length.get(), 4))
        self.app.presets.append(p)
        save_presets(self.app.presets)
        self._refresh(select_label=name)

    def _duplicate(self):
        label = self._selected_one()
        if not label:
            return
        src = self._find(label)
        new_label = self._unique_label(src["label"] + " copy")
        dup = dict(src)
        dup["label"] = new_label
        dup["group"] = "Custom"
        self.app.presets.append(dup)
        save_presets(self.app.presets)
        self._refresh(select_label=new_label)

    def _rename(self):
        label = self._selected_one()
        if not label:
            return
        p = self._find(label)
        new_name = simpledialog.askstring("Rename preset", "New name:",
                                           initialvalue=label, parent=self)
        if not new_name or new_name == label:
            return
        if any(x["label"] == new_name for x in self.app.presets):
            messagebox.showerror("Name in use", f'A preset named "{new_name}" already exists.')
            return
        p["label"] = new_name
        save_presets(self.app.presets)
        self._refresh(select_label=new_name)

    def _delete(self):
        labels = self._selected_labels()
        if not labels:
            messagebox.showinfo("No selection", "Select one or more presets first.")
            return
        if not messagebox.askyesno("Delete presets",
                                    f"Delete {len(labels)} preset(s)? This cannot be undone."):
            return
        self.app.presets = [p for p in self.app.presets if p["label"] not in labels]
        save_presets(self.app.presets)
        self._refresh()

    def _import(self):
        path = filedialog.askopenfilename(
            title="Import preset(s)", filetypes=[("JSON files", "*.json"), ("All files", "*.*")])
        if not path:
            return
        try:
            with open(path, "r") as f:
                data = json.load(f)
        except Exception as e:
            messagebox.showerror("Import failed", str(e))
            return
        items = data if isinstance(data, list) else [data]
        required = {"label", "D", "tip_clearance", "valley_undercut", "lead_in_depth", "length"}
        added = 0
        last_label = None
        for item in items:
            if not isinstance(item, dict) or not required.issubset(item.keys()):
                continue
            label = self._unique_label(item["label"])
            p = dict(
                label=label,
                group=item.get("group", "Custom"),
                D=float(item["D"]),
                P=float(item.get("P", pitch_estimate(float(item["D"])))),
                tip_clearance=float(item["tip_clearance"]),
                valley_undercut=float(item["valley_undercut"]),
                lead_in_depth=float(item["lead_in_depth"]),
                length=float(item["length"]),
            )
            self.app.presets.append(p)
            added += 1
            last_label = label
        if added == 0:
            messagebox.showerror("Import failed", "No valid presets found in that file.")
            return
        save_presets(self.app.presets)
        self._refresh(select_label=last_label)
        messagebox.showinfo("Import complete", f"Imported {added} preset(s).")

    def _export(self, selected_only):
        if selected_only:
            labels = self._selected_labels()
            if not labels:
                messagebox.showinfo("No selection", "Select one or more presets first.")
                return
            items = [self._find(l) for l in labels]
        else:
            items = self.app.presets

        default_name = "presets_export.json" if not selected_only or len(items) > 1 \
            else f"{items[0]['label'].replace('/', '-')}_preset.json"
        path = filedialog.asksaveasfilename(
            title="Export preset(s)", defaultextension=".json", initialfile=default_name,
            filetypes=[("JSON files", "*.json"), ("All files", "*.*")])
        if not path:
            return
        payload = items[0] if (selected_only and len(items) == 1) else items
        try:
            with open(path, "w") as f:
                json.dump(payload, f, indent=2)
        except Exception as e:
            messagebox.showerror("Export failed", str(e))
            return
        self.app.status.config(text=f"Exported: {path}", foreground="#0a7a0a")


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------

class App:
    def __init__(self, root):
        self.root = root
        root.title("Self-Forming Thread Negative - Designer")
        root.geometry("1150x760")

        self.presets = load_presets()

        self.D = tk.DoubleVar(value=3.0)
        self.tip_clearance = tk.DoubleVar(value=0.1)
        self.valley_undercut = tk.DoubleVar(value=0.2)
        self.lead_in_depth = tk.DoubleVar(value=1.0)
        self.length = tk.DoubleVar(value=15.0)
        self.link_defaults = tk.BooleanVar(value=True)  # auto lead-in=D/3, length=5D, clearances=f(pitch)

        self._build_layout()
        self._redraw()

    # -- layout -------------------------------------------------------
    def _build_layout(self):
        left = ttk.Frame(self.root, padding=10)
        left.pack(side=tk.LEFT, fill=tk.Y)

        right = ttk.Frame(self.root, padding=10)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        ttk.Label(left, text="Preset size", font=("", 11, "bold")).pack(anchor="w")
        preset_row = ttk.Frame(left)
        preset_row.pack(fill=tk.X, pady=(0, 10))
        preset = ttk.Combobox(preset_row, state="readonly")
        preset.pack(side=tk.LEFT, fill=tk.X, expand=True)
        preset.bind("<<ComboboxSelected>>", self._on_preset)
        self.preset_box = preset
        ttk.Button(preset_row, text="Manage...", width=9,
                   command=self._open_preset_manager).pack(side=tk.LEFT, padx=(4, 0))
        self.refresh_preset_combo(select_label="M3")

        ttk.Checkbutton(left, text="Auto-scale clearances, lead-in && length with D",
                         variable=self.link_defaults,
                         command=self._apply_linked_defaults).pack(anchor="w", pady=(0, 10))

        self._slider(left, "Major diameter D (mm)", self.D, 0.5, 25.0, 0.05,
                     on_change=self._on_D_change)
        self._slider(left, "Tip clearance (mm)", self.tip_clearance, 0.0, 0.7, 0.01)
        self._slider(left, "Valley undercut (mm)", self.valley_undercut, 0.0, 1.4, 0.01)
        ttk.Label(left, text="(clearance sliders auto-scale with the thread "
                              "PITCH at this D while the box above is checked "
                              "-- pitch/diameter isn't constant across sizes, "
                              "so this isn't just D * a fixed ratio. Drag a "
                              "slider manually to override.)",
                   font=("", 8), foreground="#666666",
                   wraplength=260, justify="left").pack(anchor="w", pady=(0, 6))
        self._slider(left, "Lead-in depth (mm)", self.lead_in_depth, 0.0, 12.0, 0.05)
        self._slider(left, "Total length (mm)", self.length, 1.0, 130.0, 0.5)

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

    # -- preset combobox ------------------------------------------------
    def refresh_preset_combo(self, select_label=None):
        current = select_label or self.preset_box.get()
        self.preset_lookup = {}
        values = []
        by_group = {}
        for p in self.presets:
            by_group.setdefault(p["group"], []).append(p)
        for group in GROUP_ORDER:
            items = sorted(by_group.get(group, []), key=lambda p: p["D"])
            if not items:
                continue
            header = f"\u2500\u2500 {group} \u2500\u2500"
            values.append(header)
            for p in items:
                values.append(p["label"])
                self.preset_lookup[p["label"]] = p
        values.append("Custom")
        self.preset_box["values"] = values
        if current in values and current in self.preset_lookup:
            self.preset_box.set(current)
        elif "M3" in self.preset_lookup:
            self.preset_box.set("M3")
        elif values:
            self.preset_box.set(values[-1])

    def _open_preset_manager(self):
        PresetManager(self)

    def apply_preset(self, p):
        """Set all fields from a stored preset dict (exact values, not
        re-derived), and select it in the combobox."""
        self.D.set(p["D"])
        self.tip_clearance.set(p["tip_clearance"])
        self.valley_undercut.set(p["valley_undercut"])
        self.lead_in_depth.set(p["lead_in_depth"])
        self.length.set(p["length"])
        if self.preset_box.get() != p["label"]:
            self.refresh_preset_combo(select_label=p["label"])
        self._redraw()

    # -- event handlers -------------------------------------------------
    def _on_preset(self, _evt=None):
        val = self.preset_box.get()
        p = self.preset_lookup.get(val)
        if p is None:
            return  # header separator or "Custom" -- no-op
        self.apply_preset(p)

    def _on_D_change(self):
        if self.link_defaults.get():
            self._apply_linked_defaults()
        self._redraw()

    def _apply_linked_defaults(self):
        if self.link_defaults.get():
            D = self.D.get()
            P = pitch_estimate(D)
            tc, vu, lid, length = defaults_for(D, P)
            self.tip_clearance.set(round(tc, 4))
            self.valley_undercut.set(round(vu, 4))
            self.lead_in_depth.set(round(lid, 3))
            self.length.set(round(length, 3))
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
        title_tag = label if label in self.preset_lookup else f"D={D:g}mm"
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
        P = pitch_estimate(p["D"])
        lines = [
            f"D            = {p['D']:.3f} mm",
            f"P (pitch est)= {P:.3f} mm",
            f"R_main (tip) = {p['R_main']:.3f} mm  (\u00d8{2*p['R_main']:.3f})",
            f"r_cut        = {p['r_cut']:.3f} mm  (\u00d8{2*p['r_cut']:.3f})",
            f"R_valley     = {p['R_valley']:.3f} mm  (\u00d8{2*p['R_valley']:.3f})",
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
        base = label.replace('/', '-') if label in self.preset_lookup else f"D{D:.3f}mm"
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
