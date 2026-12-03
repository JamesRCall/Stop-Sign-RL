# Frozen, recoverable DIRP stencil traces

Each model subfolder contains one `selected_pattern.json` copied from the
one-mask-per-model fabrication handoff. These small files preserve the original
selected grid cells and selection provenance independently of ignored run folders.
They are inputs/evidence, not disposable generated output.

| Model | Saved episode | Recoverable selection pool |
|---|---:|---|
| YOLO11 | 28 | 100-episode evaluation and five-case comparison |
| RetinaNet v2 | 2 | Five-case PPO comparison |
| Faster R-CNN v2 | 3 | Five-case PPO comparison |
| FCOS | 4 | Five-case PPO comparison |
| RT-DETR | 2 | Five-case PPO comparison |

Selection minimizes recorded area among successful episodes with explicit cell
coordinates, with final confidence and episode index as tie-breaks. It is not a
proof of global optimality or fixed-pattern physical robustness. Four larger
100-episode pools have scalar results but lack cell traces; see each JSON's
`source_pools` and `lowest_area_success_in_100_episode_summary` fields.

Coordinates refer to the original 265 × 265 sign image and 16-pixel cell grid.
Use [the original sign asset](../../stop_sign.png). The source asset and JSON
hashes are included in each print manifest. Do not replace these traces with a
baseline's optimized patch or silently choose a new test-set winner.

Regenerate fabrication-adapted masks from the repository root:

```bash
python tools/build_dirp_print_kits.py --output runs/print_review
```

The exporter defaults to these frozen snapshots. Use `--discover-saved-runs`
only to explicitly select a new set from local `runs/paper_data/` artifacts.
The 2 mm edge guard and small support webs change the original paint mask; the
generated manifest quantifies the difference. Hole positions remain unmeasured.
