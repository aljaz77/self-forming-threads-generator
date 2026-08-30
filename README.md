# Self-Forming Thread Negative — toolkit

## Files
- `self_forming_thread_gui.py` — **interactive designer**. Sliders for diameter,
  tip clearance, valley undercut, lead-in depth, and total length, with a live
  2D cross-section + 3D preview. Click "Export STEP..." to save a real solid.
- `generate_self_forming_thread_negatives.py` — headless/batch version (no GUI),
  used to generate the ready-made STEP files below.
- `M*_self_forming_thread_negative.step` — pre-generated files for standard
  sizes M1 through M12.
- `gui_preview_screenshot.png` — a screenshot of the GUI's preview panel (M6 shown).

## Running the GUI
```
pip install cadquery matplotlib numpy --break-system-packages
python3 self_forming_thread_gui.py
```
On Linux, if you get `ModuleNotFoundError: No module named 'tkinter'`:
```
sudo apt install python3-tk
```
(tkinter ships with the standard Python installer on Windows/Mac, so this is
usually only needed on Linux.)

## Geometry recap
- `R_main` (lobe tip) = D/2 + tip_clearance
- `r_cut` (cutter circle) = D/4
- `R_valley` (engagement zone) = D/2 − valley_undercut
- cutter offset from axis = R_valley + r_cut
- Cross-section = circle(R_main) minus three circles(r_cut), 120° apart
- Plain round lead-in bore (Ø = 2×R_main) at the entry, depth = lead_in_depth

Defaults (tip_clearance=0.1, valley_undercut=0.2, lead_in=D/3, length=5×D)
reproduce the reference M3 model to within 0.1% volume. Verify fit for very
small (M1–M1.6) and very large (M8+) sizes before committing to a full design —
see the caveats in the chat writeup.
