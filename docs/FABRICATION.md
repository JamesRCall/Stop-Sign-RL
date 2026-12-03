# Five-model spray-mask handoff

The current deliverable is `print_handoff/DIRP_12in_One_Mask_Per_Model/`.
Its `START_HERE_PRINTING.txt` is the printer-facing instruction sheet. Earlier
YOLO8 and multi-pass kits are archived and should not be sent for printing.

## Rebuild

From the repository root, after installing the single `requirements.txt`:

```bash
python tools/build_dirp_print_kits.py --output runs/my_print_kit
```

This produces `runs/my_print_kit/` and `runs/my_print_kit.zip`. No detector,
trained-policy replay, or Linux host is needed. The input is the five frozen
`selected_pattern.json` files in `data/patches/dirp_best_available/`, plus
`data/stop_sign.png`. Keep the frozen files under version control.

Do not use the default output path for exploratory changes: it names the active
lab handoff. Explicitly select `--discover-saved-runs` only when the study lead
approves reselecting layouts from a different local result pool.

## What is in the kit

- YOLO11, RetinaNet v2, Faster R-CNN v2, FCOS, RT-DETR; YOLO8 excluded.
- Exactly four quadrants per model, **20 STLs total**, with no extra touch-up sets.
- 304.8 mm sign frame, 8 mm apron, 1.2 mm mask face, 3 mm registration lips.
- Maximum XY footprint: 160.4 × 160.4 mm per quadrant, plus any brim/skirt.
- Engraved part codes and front-view assembly SVG/PNG for each model.
- Per-model source/selection manifest, STL hashes, mesh bounds, and area changes.

Import as millimeters at 100%. Place the broad paint-facing surface on the bed;
the registration lips point upward during printing and toward the sign in use.
Do not mirror, auto-scale, or rely on slicer nesting for assembly order. Test-fit
one actual quadrant before committing to all models. Mesh validation is not a
physical fit or printer-profile validation.

The exporter verifies watertightness, one connected body, positive volume,
winding, binary-STL scale, and planar cross-section agreement after reloading.
It also verifies that the actual openings do not add paint outside the saved
layout. These invariants are enforced before writing the final ZIP.

## Fabrication changes and missing measurements

The 2 mm protected edge band and permanent support webs modify the trained
pattern. The webs retain about 99.68–99.69% of the already edge-protected opening
area. The edge guard is an additional change, reported separately in each
manifest. Include those changes in physical-reproduction reporting and retest
effectiveness; do not claim bit-for-bit reproduction of the learned mask.

The original sign alpha image is not a dimensional drawing of the replica.
Verify actual size/corner cuts. Edge-registration clearance is nominal. Upper
and lower mounting holes were described but not measured: centerline/ruler
grooves are supplied, with no guessed through holes or alignment pins.

## Which saved layouts are recoverable?

The frozen-trace README records selection pools and limitations. YOLO11 uses
episode 28 from its traced 100-episode pool. The other four use recoverable traces
from the five-case comparison. To obtain their lower-area 100-pool layouts,
recover original traces from the Linux host: Faster R-CNN episode 68, RetinaNet
70, FCOS 67, RT-DETR 67. Those saved summaries have no selected cell coordinates.

Replaying an old policy requires the exact checkpoint, VecNormalize state,
configuration, environment code, and RNG protocol. A new replay is not a verified
recovery merely because its final score resembles the old summary.
