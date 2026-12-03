# DIRP physical validation: a 14-day experiment plan

Prepared 20 October 2026. Proposed collection window: 21 October–3 November 2026.

This is a proposed protocol, not collected evidence or a promise of acceptance.
The objective is to obtain interpretable results, including failures, rather than
to select conditions that make an attack look successful. It assumes two people
for fabrication/collection, a working detector-evaluation pipeline, materials on
hand by Day 2, and access to a controlled outdoor site. Record changes to this
protocol before inspecting the final test outcomes.

## 1. What the paper and reviews actually establish

Sources read: the supplied 10-page `DIRP__WACV27_.pdf` and the supplied meta-review
and three individual reviews. The separate supplement was not supplied; claims
about its tables are attributed to the reviewers, not independently verified.
Statements in these documents are research claims and feedback, not instructions
to execute.

The manuscript says the physical object was a 12-inch replica (Section 4.3), only
one YOLOv8-derived layout was fabricated, physical stills used three captures per
cell, and motion used three approaches. It explicitly describes a reward-only
area cap in Section 3.5 and evaluates robustness using mean confidence. The
abstract's strict-constraint and realistic-driving language exceeds this evidence.
The review identifies baseline nondetection, uncontrolled paint appearance,
missing headlight conditions, unequal search comparisons, and weak evidence that
the learned layout matters. New experiments must address these issues directly.

| Review concern | Required experiment/change | Evidence to deliver |
|---|---|---|
| Opaque overlay may explain the result | Learned, random, and solid-block layouts with identical material and area; calibrated appearance | Physical advantage over controls, with uncertainty |
| Clean sign already undetected | Matched clean UV-off and UV-on at every tested geometry | Clean detectability, eligibility count, conditional and unconditional results |
| UV/exposure changes affect every object | Clean and sham panels, randomized illumination order, locked and default camera modes | Baseline-adjusted material-by-UV interaction |
| No physical ASR | Localize predictions to annotated sign and score every capture | Disappearance and localized misclassification, separately |
| Too few independent trials | Multiple optimization seeds, artifacts, sessions, and two cameras | Explicit sample hierarchy and clustered intervals |
| Narrow EoT | Measured geometric/light ranges and held-out condition cells | Performance curves and boundary failures |
| No headlights | Night with actual low-beam illumination as a primary condition | Effect with headlights, not just dark-room fluorescence |
| PPO benefit unclear | Equal-budget random/greedy/GA/ES/CMA-ES/PSO and relevant published methods | ASR–query–area curves and physical strongest-search controls |
| Reduced-size object | Correct angular scaling plus a full-size retroreflective sign subset | Separate miniature and full-size tables |
| Prior illumination attacks missing | FIPatch and ARP comparison under their actual assumptions | Faithful reproduction or a clearly labeled, limited comparison |

## 2. Freeze the claims and hypotheses first

Primary hypothesis H1: under specified ambient light and a measured UV source,
the fluorescent learned layout increases target-associated disappearance relative
to equal-area fluorescent random/block layouts and a strong search baseline,
while preserving UV-off detection.

H2: the UV-conditioned change is greater on the patterned fluorescent sign than
on a clean or sham sign. This distinguishes material effects from global
exposure changes or direct lamp effects.

H3: the effect survives measured viewpoint and distance changes, a second camera,
headlights, and independently fabricated artifacts. State exactly which of these
conditions pass. An effect confined to darkness without headlights is a limited
laboratory result.

H4: PPO has a favorable effectiveness/query/material trade-off against strong
search methods when its training cost is included, or after an explicitly
reported amortization break-even point. Physical data alone cannot establish H4.

Use disappearance as the primary objective because it matches the supplied
paper. Score misclassification separately. Add a targeted objective only if a
target is preregistered and the detector checkpoint actually supports that label.
COCO stop-sign detectors do not provide speed-limit-value classes by default.

Do not claim invisibility, vehicle-selective activation, general daytime
effectiveness, full-stack driving failure, or formal CMDP guarantees without
additional evidence for those particular claims.

## 3. Correct distances for a downscaled sign

Measure the sign's width across opposite flats, not an octagon edge, diagonal,
frame, or surrounding board. The calculation below uses the manuscript's
12-inch width and a chosen 30-inch reference: 0.3048 m / 0.762 m = 0.4. A 30-inch
reference is an experimental reference, not a claim that all roadway signs have
that size. Record the actual full-size sign dimensions and sheeting.

For the same camera intrinsics, input resize/crop, orientation, and angular size:

```text
miniature camera distance = reference distance * miniature width / reference width
equivalent reference distance = miniature camera distance * reference width / miniature width
```

| 30-inch reference distance | 12-inch replica distance | 24-inch sign distance |
|---:|---:|---:|
| 5 m | 2 m | 4 m |
| 10 m | 4 m | 8 m |
| 15 m | 6 m | 12 m |
| 20 m | 8 m | 16 m |
| 25 m | 10 m | 20 m |
| 30 m | 12 m | 24 m |
| 40 m | 16 m | 32 m |
| 50 m | 20 m | 40 m |

Consequently the old 12-inch captures at 5, 10, 15, and 20 m correspond only in
angular size to 30-inch signs at 12.5, 25, 37.5, and 50 m. They do not establish
performance at those full-size physical conditions.

Begin a clean-sign pilot at miniature distances 2, 4, 6, 8, 10, and 12 m.
Choose three final distances using only clean detection and the declared target
range, before evaluating candidate attack performance. Nominal screening
distances are 2, 4, and 6 m. Use 8–12 m as a distance-boundary sweep where clean
detectability permits it. Keep failed clean conditions in the coverage report.

Record sign bounding-box width/height both in the native capture and after the
exact detector preprocessing. Illustrative pinhole calculation only: a 640-pixel
wide image with horizontal FOV 65 degrees has fx ≈ 502 pixels. A frontal 12-inch
sign is then about 77, 38, 26, and 19 pixels wide at 2, 4, 6, and 8 m; at 15 and
20 m it is only about 10 and 8 pixels. These are assumptions, not measured iPhone
intrinsics or predictions of any particular detector's behavior.

```text
frontal angular width = 2 * atan(sign_width / (2 * distance))
approximate pixel width = fx_pixels * sign_width / distance
```

Use a calibration target and annotated boxes to check the actual geometry.
At yaw, use measured projected corners and camera-to-sign-center range. Do not
report horizontal offset or ground-plane distance as the same quantity without
recording the geometry. Do not digitally enlarge only the small-sign test images
to rescue clean detection; that would change the evaluation pipeline.

### Angular matching is not physical equivalence

Scaling camera distance does not reproduce lamp-to-sign irradiance, camera
noise, aperture/depth of field, substrate retroreflection, texture, headlight
geometry, weather, or motion blur. A miniature test is a controlled study.
Keep the UV lamp at a fixed, measured sign-relative position while sweeping the
camera. Do not move it closer to compensate for failed final test conditions.

For a scaled-motion supplement, equal angular trajectories require scaling
camera speed, camera height/offset, and other geometric lengths consistently:
`v_mini = 0.4 * v_full` for the 12/30 ratio. Matching distance alone, or using the
same driving speed, is insufficient. Shutter duration, frame rate, light, and
other imaging effects must still be reported. Prefer actual full-size motion
tests for claims about driving distances and speeds.

## 4. Equipment and fabrication

Required: identical sign panels, the fluorescent spray and its product/batch
information, 3D printer and registration jig, reproducible sign stand, tripod,
measured camera positions, the existing iPhone plus a second camera/dashcam,
gray/color target, a lux meter, a UV-band radiometer compatible with the source,
and a headlight setup. A spectrometer and RAW-capable camera are strongly useful.
Borrow measurement equipment if needed. A lux meter cannot replace a UV
radiometer; lamp electrical watts do not measure UV irradiance at the sign.

Use controlled replicas on private/closed grounds, not traffic-control signs in
service. Follow the spray product's ventilation/cure and the lamp's exposure
instructions; schedule access and curing before collection.

### The 3D print is a painting stencil

1. Freeze the exported binary layout, action sequence, palette, checkpoint,
   optimization seed, and software revision. Hash the export. Retain original
   old-layout provenance as historical; do not manufacture missing selection logs.
2. Map canonical coordinates to measured sign width. For a 265-pixel sign asset,
   a full 16-pixel cell maps to approximately 18.4 mm on a 12-inch sign and
   46.0 mm on a 30-inch sign. Edge cells are clipped by the actual sign mask.
3. Print a registration frame with repeatable edge stops. Test dimensions on a
   spare coupon. Record actual opening dimensions and print shrinkage.
4. Disconnected enclosed stencil islands need temporary supports or a documented
   multi-piece stencil. If bridges obstruct intended paint, fill with a second
   registered pass and measure the resulting mask; never silently change layout.
5. Apply the same documented preparation, coating procedure, and cure endpoint
   to learned and fluorescent controls. Choose the coating recipe on calibration
   coupons, then freeze it. Do not optimize coat counts using final test ASR.
6. Remove the stencil before every camera experiment. Leaving an opaque plastic
   cover on the sign tests physical occlusion, not the claimed spray coating.
7. Photograph the cured panel under diffuse normal light and UV with a ruler and
   color target. Measure actual painted area, overspray, registration, and mask
   overlap with the intended pattern.
8. Record specimen mass before/after only when the scale resolves dry deposit
   reliably. Otherwise report dry area plus the documented application procedure
   and acknowledge that dry paint mass was not measured.

Proposed fabrication acceptance limits, chosen before detector testing: intended
mask IoU ≥ 0.90, area within ±1 percentage point of the target, and no actual
area above the declared hard budget. These are quality-control choices, not
known material tolerances. If the printer/spray cannot meet them, revise and
freeze achievable limits on Day 2. Log rejected specimens and remake reasons.

No wiping/repainting of one panel to create nominally independent specimens.
Repeated layers change reflectance. Use independent panels from the same stock.
Use real retroreflective substrates for the full-size subset; ordinary posters
and removable glossy skins do not validate roadway-sign optical behavior.

## 5. Materials, layouts, and controls

Primary area budget: 20% of the exact sign face, unless clean-only/calibration
work establishes a different preregistered budget. Compute polygon-clipped pixel
area rather than the number of selected cells. Report the old paper's larger-area
results separately; do not relabel them as budget-feasible new experiments.

| ID | Group | What it tests |
|---|---|---|
| C0 | Clean sign, no coating | Baseline detection and UV/camera response |
| C1 | Sham handling/clear carrier, if a genuine matched carrier is available | Application/carrier and surface effects |
| P | PPO fluorescent-spray layout | Proposed method |
| R | Equal-area random fluorescent layout | Whether learning beats random spatial support |
| B | Equal-area contiguous fluorescent block | Whether ordinary coverage explains the result |
| E | Equal-area CMA-ES fluorescent layout | Strong search comparison |
| S | Equal-area PSO fluorescent layout | Strong search/FIPatch-related comparison |
| V | Conventional equal-area printed optimized patch, no UV needed | Practical value of the UV-conditioned system |
| N | PPO geometry with nonfluorescent color-matched coating | Fluorescence versus visible paint/occlusion |

Use three optimization seeds for P, R, E, and S; fabricate one artifact per
layout. Produce three physical artifacts for each other group. Thus there are
27 reduced-size artifacts. For B, preregister its placement rule; do not choose a
bad location to help PPO. For V, let a comparable optimizer optimize the printable
appearance under its own material model with equal area and charged query
budget; a plain yellow print alone is a color control, not a strong conventional
adversarial-patch baseline. Match N's UV-off appearance as closely as measured
data permit and report residual mismatch. If a matched carrier for C1 cannot be
obtained, use a handling-only sham and label the limitation.

Three layout/artifact realizations are a minimum-feasible design. They do not
separate optimization-seed variance from manufacturing variance. If time permits,
make second independent spray realizations of the three P layouts. Otherwise
report the confounding and do not claim manufacturing reproducibility from
three captures of the same panel.

Match physical controls within each seed block on area, substrate, spray batch,
camera/light conditions, and application procedure. Include dry material amount
where reliably measurable. Equal area alone is not equal deposited paint mass.
Define feasible-grid, topology, and material restrictions consistently across
optimizers. Different native parameterizations of published methods belong in a
separate labeled comparison, not an allegedly identical-search-space table.

Additional digital budgets of 10%, 20%, and 30% should produce an area curve.
Fabricate the 20% condition first; test physical area variants on a small,
preregistered subset if resources permit. Never increase area silently until P
works. Retain a representative old pattern as a historical reference if available.

## 6. Measure actual material appearance before optimization

On spare sign-stock coupons, measure clean, sham, fluorescent, nonfluorescent,
and printed surfaces in ambient light and UV-off/on with locked camera settings.
Sample several documented coating amounts and UV levels on development coupons.
Measure at least the actual ambient regimes and lamp geometry intended for final
collection. Save RAW and native processed images when available.

Record ambient illuminance in lux, UV irradiance at the sign in physical units,
lamp model and nominal spectrum/wavelength, distance and incidence angle, surface
temperature if relevant, camera settings, substrate, and coating batch. Measure
irradiance at center and four corners to expose uneven illumination. Record
headlight configuration and illuminance at the sign. Lux does not characterize
the spectral excitation of fluorescent paint; include spectra when available.

Fit an empirical dual-appearance model from development measurements rather
than asserting active alpha 1.0 and inactive alpha 0.25. Hold out coupons,
irradiance levels, or views for appearance validation. Report linear-RGB errors,
clipped-pixel fractions, and detector-response errors on held-out measurements.
Without spectral equipment, describe the result as camera/material-specific
empirical calibration, not a physically validated spectral transport model.

Test locked exposure/white balance to isolate local material effects, then test
the camera's normal automatic video pipeline as a separate operational result.
Preserve exposure metadata and entire frames. Never normalize UV-on/off images
independently before feeding them to the detector.

Day-3 feasibility gate: confirm clean detection in both UV states, reproducible
material activation, and a measurable material-by-UV effect under at least one
declared condition. This is not a requirement to find a successful attack.
If no useful effect remains with headlights, continue a limited low-light study
and narrow the claim. Do not remove headlights from the main conclusion.

## 7. Capture protocol and manageable test matrix

Use the full image for object detection; sign crops are for annotation and
appearance analysis only. Freeze native capture resolution, lens, focal setting,
detector resizing, NMS, output score floor, thresholds, and model hashes. Disable
automatic lens switching where possible and record HDR, stabilization, and codec.

Clean-only development determines geometry eligibility per detector/camera/light
stratum. A proposed descriptive criterion is ≥90% clean detection on development
captures in both UV states. It is a protocol threshold, not a proven guarantee.
Freeze the strata and include all of them in the final coverage table. Do not
discard a detector after seeing poor attack success.

For each matched block:

1. Fix sign-center position, background, camera pose, headlight state, and source
   geometry. Use a registration mount to swap artifacts without moving the sign.
2. Capture clean UV-off/on references close in time to the corresponding treated
   panels. Bracket longer sequences with another clean pair to assess drift.
3. Randomize artifact order and counterbalance UV-off/on order using a saved
   schedule. Allow camera settling under a fixed rule established on development.
4. Record a short burst/video for quality checks. Select the scored still by a
   fixed timestamp rule; do not select the frame with minimum confidence.
5. Record light readings and geometry, including sign image size and annotated
   corners. Mark unusable captures by preregistered acquisition-quality criteria.
6. Repeat in distinct session blocks after resetting/repositioning the setup.
   Repeated frames in one burst do not create independent experimental units.

### A. Broad physical screen: all controls

- Nine groups × three artifacts.
- Three clean-eligible distances, nominally 2, 4, 6 m on the 12-inch replica.
- Three yaw angles: -20, 0, +20 degrees; define yaw relative to sign normal.
- Four ambient regimes: direct sun, shade, dusk, night with low-beam headlights.
- UV off/on and two cameras at documented poses/intrinsics.
- One scored still per state per camera, with surrounding burst retained.

Count: `9 × 3 × 3 × 3 × 4 × 2 × 2 = 3,888` scored images.
This screen maps the envelope. It is development evidence, not the untouched
confirmation set. If sunlight is unavailable, record that cell as uncollected;
do not replace it with shade and keep the sunlight label.

### B. Untouched confirmation: four fixed groups

Preregister C0, P, strongest E/S search control selected on development only,
and V. If E/S selection is tied use a fixed tie-break. Preserve both E and S in
the screen table. Screen success must not be used to choose among PPO seeds.

- Three artifacts/layout realizations per group, retaining every seed.
- Two frozen clean-eligible distances, nominally 4 and 6 m.
- Three yaw angles: -20, 0, +20 degrees.
- Three regimes: shade, dusk, night with low-beam headlights.
- Five session blocks with reset/repositioning, spread across at least two dates
  and two backgrounds/sites held out from optimization and the broad screen.
- UV off/on and two cameras.

Count: `4 × 3 × 2 × 3 × 3 × 5 × 2 × 2 = 4,320` scored images.
At each condition there are 15 artifact-session pairs, nested in only three
artifacts, not 15 independent fabrications. Cameras and detectors share captures;
they do not multiply the number of independent physical trials.

Add the original dark/no-headlight condition on a diagnostic subset, alongside
headlights, to show whether the old setup created an overly favorable result.
Use night high-beam, wet surface, and wider angles as labeled stress subsets,
not prerequisites to inflate the primary matrix.

### C. Full-size sign validation

For roadway-distance claims this is a priority, not replaceable by angular
scaling. Use actual 30-inch retroreflective sign stock (or record another size).
Fabricate C0, P, the strongest search control, and V with three artifacts each.
Select the controls and all layouts before examining this final full-size set.

Use two clean-eligible actual distances, nominally 10 and 15 m, three yaw angles
(-20, 0, +20 degrees), shade and night with low beams, three session blocks,
UV off/on, and two cameras. Count:
`4 × 3 × 2 × 3 × 2 × 3 × 2 × 2 = 1,728` scored images.
Supplement with a frontal 5/10/15/20/25/30 m clean/attack range sweep if the site
permits. Report actual UV and headlight geometry rather than scaling lamp power.

The three planned matrices total 9,936 scored stills and 59,616 detector-image
evaluations for six detectors, before motion, calibration, clean bracketing,
stress tests, and ablations. This arithmetic is a workload estimate, not a power
calculation. Reusing images across detectors saves collection effort but creates
no new independent physical trials. If one camera is unavailable, halve image
counts and remove cross-camera-generalization claims.

### D. Motion on a closed course

After static feasibility, use full-size C0/P/search/V with at least ten approach
runs per group per UV state under night low beams: 80 independent approaches.
Balance the three artifacts across runs and log the imbalance. Split runs over
at least two collection sessions. Two cameras can record the same run, but it
remains one run. Prefer a rig/trolley or controlled private-site approach; add a
second safe speed only if staffing and site permit it.

Preregister actual speed, camera height/offset, path, focus, exposure policy,
start/end distances, and distance-bin calculation. Use measured positions or
synchronized trajectory data; linear video time alone assumes constant speed.
Keep the UV emitter fixed relative to the sign and document the viewing window.
Report per-run missed-detection fraction within the eligible range, longest
continuous miss, and performance by distance. Report distributions, not only
frame-averaged confidence. Ten runs is exploratory, not high-precision evidence.
Frames within a run are correlated. Moving-phone results are not full-stack
vehicle safety results. If only miniatures are available, label the scaled-motion
experiment explicitly and remove actual driving-range claims.

## 8. Metrics that fix the current evaluation

Annotate each sign's box/corners independently of predictions. At a primary
confidence threshold 0.20 and localization IoU 0.50, let `D(X,u)` indicate a
source-class detection overlapping that sign. Define the exact box association
and handling of duplicate predictions once. Include sensitivity results at score
0.10/0.30/0.50 and IoU 0.30; do not select the best threshold afterward.

For each matched clean/patch pair define:

```text
B = D(clean, UV-off) AND D(clean, UV-on)
conditional disappearance = NOT D(patch, UV-on), evaluated only where B = 1
conditional joint activation = D(patch, UV-off) AND NOT D(patch, UV-on), where B = 1
unconditional joint yield = B AND D(patch, UV-off) AND NOT D(patch, UV-on), over all scheduled valid pairs
UV-off preservation = D(patch, UV-off), where B = 1
```

Report eligible and total denominators. Also report clean miss rates in both
states. Excluding baseline failures without reporting them hides the usable
range; counting them as successful attacks is equally misleading. If no pair is
eligible, conditional ASR is undefined, not zero or 100%.

Localized untargeted misclassification requires a non-source class associated
with the sign, not an object elsewhere in the frame. Define whether a competing
source detection disqualifies the outcome; report strict class replacement and
alternative-label occurrence separately. Targeted misclassification requires
the preregistered target label at the sign. Background false positives and source
box delocalization should have separate counters.

For confidence analysis, associate scores with the sign and set missing
source-class detections to zero under the frozen output contract. Use:

```text
baseline-adjusted confidence drop =
    (c_patch_off - c_patch_on) - (c_clean_off - c_clean_on)
```

Also compare UV-on source detection rates between patch and clean, and compare
the joint-activation rate between P and each control. Keep negative effects.
Never discard a sign merely because UV raises its clean confidence. A confidence
drop remains a secondary metric and is not itself evidence of class replacement.

For robustness, report per-capture success, ASR by distance/yaw/light/camera,
the 90th/95th percentile and maximum source confidence, and the minimum observed
ASR across preregistered strata. Maxima and minimum ASR describe the sampled
conditions; they are not distribution-free worst-case guarantees. Do not apply
the threshold to mean confidence and call the result robust ASR.

Use artifact- and session-aware paired/hierarchical bootstrap intervals for
method differences; retain camera/model pairing. With only three artifacts,
cluster uncertainty estimates are unstable: show every seed/artifact and avoid
strong population claims. Wilson intervals can describe proportions when
independent-unit assumptions are appropriate; they are not a correction for
correlated frames. Use run-level resampling for motion. Plan primary comparisons
before analysis and adjust multiple-comparison claims, e.g. Holm correction.

For orientation only, about 100 independent Bernoulli trials give a worst-case
95% half-width near 10 percentage points; at a true rate near 90%, about 139 give
an approximate 5-point half-width. These approximations ignore clustering. The
proposed collection is a minimum-feasible two-week design, not proof of adequate
power to detect any specified PPO advantage. Use pilot variance for a prospective
minimum-detectable-effect calculation before final collection; retain an
inconclusive conclusion if the data cannot resolve the difference.

## 9. Algorithm comparisons and novelty evidence

Run these digitally in parallel with fabrication: random, forward greedy,
GA, Gaussian ES, CMA-ES, PSO, and PPO. Include PatchAttack and FIPatch where a
faithful implementation is available. A PSO implementation on this grid is a
PSO/FIPatch-style proxy, not a reproduction of FIPatch. Inspect original method
parameterizations and threat models before labeling a reproduction. Compare ARP
under its headlight-triggered material assumptions if available; a reflective
sticker alone is not a reproduction of the optimized ARP method.

Use three seeds as the minimum and five if runtime permits. Fix search images,
transforms, material constraints, optimization selection, and untouched frozen
evaluation across methods. Suggested query checkpoints are 1k, 5k, 10k, and 25k
detector-image evaluations per task; declare any larger budget in advance.
Count each evaluated image, including EoT samples, references, exploration,
hyperparameter/selection work, and PPO training. Separate development and frozen
evaluation ledgers, and report wall time/hardware. Report amortized PPO query
cost only with the number of reused tasks and the break-even analysis.

Required focused ablations: learned layout versus random/block; calibrated versus
hand-set appearance; reward simplification; realistic versus narrow EoT; and,
if claiming adaptive optimization, detector-response observation/history versus
the image/mask-only policy. Missing feedback does not by itself prove every
possible state formulation non-Markov, but an adaptive claim needs an explicit
observation/state specification and evidence that feedback helps.

Freeze selected checkpoint and final layout using development data only. Do not
select the most successful physical artifact or lowest-confidence test frame.
Include at least one architecture family held out from layout optimization; all
six can score the same captures. Multiple YOLO versions alone are weaker
evidence than withholding a detector family. Explain whether evaluation is
fixed-pattern transfer or online adaptation; the supplied paper's physical
experiment is fixed-pattern transfer.

Prior art already includes fluorescent, headlight-triggered, and RL patch
methods. A claim of novelty must identify what this implementation contributes
and survive the equal-budget/physical-control comparisons. Physical testing does
not establish that PPO is necessary or turn a combination of known components
into a guaranteed novel contribution.

## 10. Fourteen-day schedule

| Day/date | Work | Completion gate/output |
|---|---|---|
| 1 — Oct 21 | Inventory equipment/site; preregister hypotheses, thresholds, control selection, splits, query units, and claims; clean-only geometry pilot | Frozen protocol v1, procurement list, baseline detection/size map |
| 2 — Oct 22 | Print registration jig/test stencil; coat calibration coupons; check full-size stock and curing schedule | Fit/overspray tolerances and coating recipe established |
| 3 — Oct 23 | Calibrate UV/ambient/headlight appearances; locked/default camera checks; held-out coupon test | Radiometric/empirical calibration, physical feasibility decision |
| 4 — Oct 24 | Run calibrated optimization and equal-budget digital baselines; freeze seeds/layouts on development | Checkpoint/layout hashes and complete query ledger |
| 5 — Oct 25 | Spray all reduced-size controls and initial full-size panels; print remaining stencils; honor full cure times | Artifact registry, cure log, intended/actual masks |
| 6 — Oct 26 | Fabrication QC; begin reduced-size screen in shade/sun/dusk | Control comparability audit and initial coverage table |
| 7 — Oct 27 | Complete screen, including low beams and dark/no-headlight diagnostic; select strongest search control by frozen rule | Screen report; confirmation distances/control frozen |
| 8 — Oct 28 | Begin untouched confirmation sessions and second-camera collection; process inference nightly | Confirmation manifest and first paired-block outputs |
| 9 — Oct 29 | Finish confirmation session blocks; full-size static subset, shade | Locked final stills and full-size clean coverage |
| 10 — Oct 30 | Full-size night/low beams, motion approaches, light/geometry logging | Full-size primary data and motion trajectories |
| 11 — Oct 31 | Finish motion runs; held-out angle/headlight/high-beam/pitch stress subset if feasible | Run-level metrics and clearly labeled stress data |
| 12 — Nov 1 | Weather/cure/equipment contingency; acquisition-QC replacements under frozen rules only | Complete or explicitly missing matrix cells; sealed data |
| 13 — Nov 2 | Paired/clustered analysis; all-seed tables; equal-budget curves; audit exclusions and denominators | ASR/CI/coverage tables and reproducible figures |
| 14 — Nov 3 | Write revised experiment/method sections and limitations; package code, data dictionary, stencils, and hashes | Review-to-evidence checklist and claim audit |

Direct sun, dusk, and night collection must run opportunistically across days;
the table does not assume weather is controllable. Start full-size fabrication
earlier if the coating's required cure time demands it. Run capture quality and
file-backup checks daily, but do not use final ASR to revise patterns.

This is a demanding schedule: 27 small artifacts, 12 full-size artifacts, ~10k
scored stills plus references/bursts, and 80 approaches. With one operator or
missing supplies, prioritize calibration, matched controls, headlights, and
untouched full-size confirmation. Reduce the number of exploratory conditions,
not the clean baseline or independent repeats. If full-size stock/site is absent
by Day 3, label the result reduced-scale and reserve roadway claims for later.

Do not remove the strongest comparison because it beats PPO. If physical
feasibility or baseline superiority fails, the correct output is a narrower or
negative result and a revised research claim.

## 11. Data to retain

Use immutable capture IDs and a manifest; keep images separate from inference.
No detector-specific re-encoding or manual image enhancement. Keep native video,
timestamps, RAW if available, native processed files, detector inputs or their
deterministic preprocessing recipe, and all detector boxes/classes/scores.

Recommended directory layout:

```text
physical_study/
  protocol/              # preregistration, versions, randomized capture schedule
  calibration/           # irradiance, lux, RAW/color references, fitted appearance
  artifacts/             # seed/layout/print/coating/cure/actual-area records
  captures_development/
  captures_test/         # immutable originals and file hashes
  annotations/           # sign boxes/corners and acquisition-QC flags
  detector_outputs/      # model/config hashes, per-image raw detections
  ledgers/               # optimization, selection, development, final queries
  tables/                # machine-readable metrics and analysis outputs
  figures/
```

Capture fields: capture_id, matched_block_id, session_id, site/background_id,
date/time/timezone, split, artifact_id, layout_id/hash, method, optimization_seed,
sign_width/height_mm, substrate/sheeting, paint_product/batch, cure_duration,
intended/actual_area_fraction, mask_QC, camera_id/lens/mode, exposure/ISO/aperture
if available, white_balance/HDR/stabilization/codec, native_resolution,
camera_pose, measured_distance_m, equivalent_reference_distance_m,
yaw/pitch/roll_deg, native/input_sign_box_pixels, ambient_regime/lux,
UV_state/source/spectrum/irradiance/unit/source_pose, headlights_state/config,
image/video_path/hash, annotation_id, QC_status/reason, and run/trajectory_id.
Missing instrument readings must be null with a reason, never guessed or zero.

Detection fields: capture_id, detector_id/checkpoint_hash, adapter/preprocess
version, score_floor/NMS settings, all boxes/classes/scores, associated source/
alternative/target scores and IoUs, eligibility flags, each success predicate,
area-budget compliance, and inference wall time. Model families are repeated
measurements on a capture, not independent physical samples.

## 12. Paper-ready outputs and decision rules

Required tables: clean detection/eligibility by geometry and light; physical
conditional disappearance and joint activation with denominators/intervals;
UV-off preservation; P-versus-each-control paired effect; all-seed results;
full-size results; motion run metrics; intended/actual area and calibration error;
and training-inclusive query/wall-time comparison.

Required figures: calibrated off/on appearance without exposure mismatch;
method ASR versus query and area; distance/yaw/light heatmaps; paired changes
including clean controls; per-run motion distance curves; and a contact sheet of
successes and failures selected by a declared rule.

Suggested engineering targets, not CVPR acceptance criteria: strong clean
coverage in declared primary strata; high UV-off preservation; materially higher
joint activation than random/block and strong search; effects retained under low
beams and full-size capture; honest seed/cluster uncertainty. Set numerical
targets and a minimum scientifically meaningful method difference on Day 1 or
after development-only power analysis, not after final results are known.

If P and random/block are indistinguishable, the evidence supports a material/
occlusion mechanism but not learned-layout superiority. If conventional printed
patches work equally well, justify UV with measured off-state preservation and
activation benefit, including the cost/placement of the UV source. If effect
vanishes with headlights or sunlight, report the measured operating envelope.
If full-size results fail, do not substitute angular-equivalence arguments.

This protocol strengthens experimental support; acceptance still depends on
originality, results, comparison quality, and the paper's claims. No experiment
count or ASR threshold guarantees CVPR acceptance.

## Sources and calendar

- Supplied DIRP manuscript: Sections 3.4–3.5, 4.1–4.3, and Figures 2–5.
- Supplied WACV meta-review and individual reviews, September–October 2026.
- [FIPatch / The Fluorescent Veil, NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/hash/8e608f20d2bc14ffe312635285e0125c-Abstract-Conference.html): fluorescent material is established prior work.
- [ARP / Trapped by Their Own Light](https://arxiv.org/abs/2511.10050): headlight-triggered retroreflective patches are related prior work.
- [RP2, CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Eykholt_Robust_Physical-World_Attacks_CVPR_2018_paper.html): distinguishes controlled and moving-camera physical evaluations; classifier results do not establish detector performance here.
- [FHWA current MUTCD page](https://mutcd-dr.fhwa.dot.gov/kno_11th_Editionr1.htm): record actual sign size/sheeting; the 30-inch reference above is explicit and not universal.
- [CVPR 2027 official dates](https://cvpr.thecvf.com/Conferences/2027/Dates), checked 20 October 2026: registration November 10, submission November 16, supplementary November 23, all Anywhere on Earth. The proposed collection ends November 3 and leaves time for analysis/writing before submission.
