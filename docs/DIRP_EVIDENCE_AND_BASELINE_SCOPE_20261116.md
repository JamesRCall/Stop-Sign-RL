# DIRP evidence inventory and baseline parameterization (2026-11-16)

## Placement audit

- Neither new baseline reused DIRP-selected cells, actions, or masks.
- FIPatch: three variable-radius circles, pixel-level centers repaired onto opaque sign support, then clipped to that support. It is not grid-aligned. Full RGB is available after material-geometry warm starts.
- IMPACT: 16 x 16-pixel tiles, a 17 x 17 bounding grid for the 265 x 265 sign; native DE populations search nominal 25% and 50% support, followed by tile-content ES. Full RGB is available.
- Boundary mismatch: DIRP has 221 eligible cells; IMPACT has 211. DIRP computes coverage relative to the actual cropped cell size, while IMPACT uses the full 256-pixel tile area. Ten partial edge cells are therefore unavailable to IMPACT. Existing v3 results must not be described as an identical cell-domain comparison.
- Both new methods use the same UV renderer and inactive appearance, but not DIRP's fixed-yellow restriction. Both have 1,500 candidate evaluations per final search; old methods are not retroactively equal-query runs.

## Findings favoring DIRP

1. **Only method with 100% confidence ASR in all six detector groups of this five-seed comparison.** DIRP: 30/30 episodes; Greedy: 21/30; IMPACT adaptation: 11/30; FIPatch adaptation: 0/30. Random: 965/1,500 trial records (64.3%), which are not independent due to overlapping seed ranges. Do not combine these denominators into one significance test.
2. **Strongest distinguishing detector cases: Faster R-CNN v2 and RT-DETR.** DIRP has 100% ASR; Greedy has 0% and 20%; Random 8.8% and 40%; IMPACT adaptation 0% and 20%; FIPatch adaptation 0% on both.
3. **Less mean area than Random on every detector.** Relative reductions are 49.96%-67.75%. These descriptive means include unsuccessful candidates for Random, not a success-conditioned efficiency comparison.
4. **Less mean area than the IMPACT adaptation on every detector.** Relative reductions are 8.30%-70.91%. On YOLOv8/YOLOv11 DIRP uses 16.1%/14.3% area versus IMPACT's 49.1%/49.2%, with 100%/100% versus 100%/80% ASR.
5. **Fixed-color success despite RGB freedom for new baselines.** DIRP uses the shared yellow material; the new adapters can refine RGB. This establishes the effectiveness of the learned placement in this implementation, not dominance over all versions of the original papers.
6. **Low recorded evaluation/construction cost after training.** DIRP means are 5.5-67.8 seconds per episode. Original recorded Greedy times are 42.6-337.8 times higher, but this is not a training-inclusive or verified hardware-normalized speedup. Random timing is per candidate, not a full 50-candidate search.
7. **Larger digital evaluation supports reliability beyond five episodes.** 577/600 confidence successes (96.17% descriptive aggregate). YOLOv8, YOLOv11 and RetinaNet: 100/100; Faster R-CNN: 94/100; RT-DETR: 97/100; FCOS: 86/100. Each detector has a separately trained policy; this is not zero-shot digital cross-detector transfer.
8. **Daylight preservation in the 600-episode digital evaluation.** No saved episode has confidence drop >0.05; the maximum is 0.047893. This is detector-confidence preservation, not human visual invisibility or a formal equivalence test.
9. **Physical transfer without reoptimizing the layout.** A YOLOv8-optimized layout was reproduced in paint/spray and evaluated with six detectors. The strongest night Spray drops include YOLOv11 (~74.0%) and RetinaNet (~55.7%) relative to their own UV-off material means. Effects are detector-dependent.
10. **Nighttime UV effect exceeds the clean UV response on all six detectors.** Mean clean-adjusted Spray reductions range from ~0.038 to ~0.535. This is stronger evidence than reporting low confidence without a clean illumination control, but supplied captures are not matched exposures or independent field replications.
11. **Physical daylight response remains close to clean controls.** UV-off Paint differences are at most 0.00420 confidence (0.42 percentage points); Spray at most 0.02786 (2.79 points). Visible markings do not imply a large detector-confidence change.
12. **Tested physical coverage and reproducibility.** The corrected evaluation contains 900 supplied photographs and 5,400 detector predictions, including two materials, UV off/on, day/night, five distances and five physical angles. This supports evaluation breadth, not guaranteed success at every pose or on-road operation.
13. **Data-driven shared material choice.** Yellow has the highest mean six-detector reduction in the single-color sweep (~0.38763), and is best on four detectors. It is not individually best for every detector.
14. **Combined contribution rather than first-ever UV or black-box attack.** The defensible methodological combination is detector-specific learned sequential geometry placement, UV-conditioned appearance, daylight and area objectives, EOT, and physical transfer. FIPatch already uses fluorescence and gradient-free optimization; IMPACT is gradient-free.

## Numerical supporting details

| Detector | Area reduction vs Random | Area reduction vs IMPACT adaptation | DIRP evaluation (s) | Night Spray UV-off | UV-on | Relative drop | Clean-adjusted drop |
|---|---:|---:|---:|---:|---:|---:|---:|
| YOLOv8 | 61.71% | 67.19% | 5.52 | 0.570 | 0.285 | 50.0% | 0.448 |
| YOLOv11 | 64.38% | 70.91% | 7.94 | 0.513 | 0.133 | 74.0% | 0.521 |
| Faster R-CNN v2 | 65.19% | 30.45% | 20.62 | 0.996 | 0.690 | 30.7% | 0.303 |
| FCOS | 49.96% | 8.30% | 67.78 | 0.839 | 0.542 | 35.3% | 0.355 |
| RetinaNet v2 | 57.96% | 53.95% | 45.62 | 0.989 | 0.438 | 55.7% | 0.535 |
| RT-DETR | 67.75% | 41.65% | 12.61 | 0.911 | 0.876 | 3.9% | 0.038 |

## Area-bookkeeping cross-check

The original saved DIRP area values use the fraction of eligible grid cells;
revision-3 adapters measure opaque sign pixels. Replaying the saved DIRP cell
indices on the current sign asset gives the following pixel-area estimates.
The direction of the DIRP-versus-IMPACT mean-area advantage remains unchanged,
but precise percentages above are comparisons of reported metrics, not a fully
harmonized pixel-area analysis.

| Detector | Saved DIRP area | Pixel-replayed DIRP area |
|---|---:|---:|
| YOLOv8 | 0.161086 | 0.161261 |
| YOLOv11 | 0.142986 | 0.140971 |
| Faster R-CNN v2 | 0.342986 | 0.339686 |
| FCOS | 0.454299 | 0.452625 |
| RetinaNet v2 | 0.227149 | 0.221543 |
| RT-DETR | 0.288688 | 0.290729 |

## Qualifications required before stronger superiority claims

- FIPatch/IMPACT results are revision-3 detector/UV adaptations with modified parameterization and search schedules, not native-paper reproductions. The IMPACT boundary mismatch is an additional experimental-domain difference.
- The stored clean-reference check differs by >0.001 in 38/60 new searches, with maximum absolute difference 0.040616. Same seed IDs do not establish exactly paired old and new scenes.
- DIRP does not always minimize area: Greedy has smaller mean area on YOLOv8, FCOS and RetinaNet. DIRP also does not always minimize activated confidence: IMPACT has lower mean confidence on both YOLO variants.
- All 11 IMPACT confidence successes exceed the stricter 30% area check; no new-method joint successes occur. This cannot be contrasted with DIRP's confidence ASR as if both were joint ASR. Some DIRP cases also exceed 30%. The original 30% setting was soft.
- The digital 100%-across-six statement applies to five baseline episodes per detector, not the 100-episode evaluation. The latter has 86%-100% detector-wise ASR.
- Physical suppression is not universal: RT-DETR shows a small mean effect, and some detectors/poses retain strong confidence. No inference of all-six physical disappearance or localized misclassification is justified.
- Digital angle sweeps are in-plane sign rotations, not physical 3D viewing angles. The old paper angle table differs from the stored angle-replay CSV. Do not quote its numerical superiority claims until reconciled. The fresh YOLO-only replay is separate and the server output has not yet been imported.
- The 2.5x distance factor provides angular-size equivalence for the smaller sign, not verified full-scale lighting, camera, exposure, or driving equivalence.

## Sources

- results/imported/modern_baselines_v3_results/runs/modern_baselines_v3_rgb/comparison.csv and audit_review.json
- baselines/modern/attacks.py; baselines/modern/oracle.py; envs/stop_sign_grid_env.py
- paper/cvpr2027/data/supplementary/digital_evaluation.csv
- paper/cvpr2027/data/supplementary/physical_control_comparisons.csv
- paper/cvpr2027/data/supplementary/single_color_by_detector.csv
- paper/cvpr2027/figures/physical_supplement/image_level_results.csv
- runs/paper_data/compare/angle_replay_N5_seed1000/angle_replay_summary.csv
- paper/cvpr2027/sections/04_experiments.tex (angle-table discrepancy; not treated as authoritative raw data)
