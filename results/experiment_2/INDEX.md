# Experiment 2 Results

Research question: does persistence-oriented training produce a more stable and robust latent dynamical regime around the mature morphology than a Growing NCA with continuous mature hidden-state restoration?

This is a compact viewing bundle for gecko and butterfly. Population figures and summary tables use the 30 recorded stochastic rollout replicas per model. Snapshot series and PCA figures are published only for the three illustrative replicas already selected in each model's local `analysis` folder; the final-population figures show all 30. These are rollout replicas of one checkpoint per model and morphology, not independent trainings. No simulations or analyses were rerun for this export.

## Start Here

| Morphology | Morphological stability | Hidden deviation from control | Anatomical erasure masks |
| --- | --- | --- | --- |
| Gecko | [MSE and IoU](gecko/morphological_stability_recovery.png) | [Hidden RMS](gecko/hidden_divergence_from_control.png) | [Masks](gecko/primitive_erase_masks.png) |
| Butterfly | [MSE and IoU](butterfly/morphological_stability_recovery.png) | [Hidden RMS](butterfly/hidden_divergence_from_control.png) | [Masks](butterfly/primitive_erase_masks.png) |

Each selected replica folder contains morphology snapshots, hidden PCA in 2D and 3D, and coordinate and explained-variance CSVs:

| Morphology | Persistent NCA | Growing NCA + restore |
| --- | --- | --- |
| Gecko | [003](gecko/persistent/replicate_003/), [025](gecko/persistent/replicate_025/), [029](gecko/persistent/replicate_029/) | [017](gecko/growing_restore/replicate_017/), [013](gecko/growing_restore/replicate_013/), [001](gecko/growing_restore/replicate_001/) |
| Butterfly | [026](butterfly/persistent/replicate_026/), [010](butterfly/persistent/replicate_010/), [011](butterfly/persistent/replicate_011/) | [023](butterfly/growing_restore/replicate_023/), [006](butterfly/growing_restore/replicate_006/), [018](butterfly/growing_restore/replicate_018/) |

Selection follows the saved figure-replica selection: the three finite control trajectories closest to median time-averaged log1p MSE and mean IoU, with IQR scaling. Selected IDs are published in `figure_replicas.csv`.

## Final Populations

Final RGBA state of all 30 replicas at step 10,000, one figure per model and condition. The figures are drawn from snapshots saved during the original runs; no simulation was rerun. A replica that diverged numerically or never reached the target would be marked in its panel; none did.

| Morphology | Model | Control | Hidden noise | Anatomical erasure |
| --- | --- | --- | --- | --- |
| Gecko | Persistent NCA | [Control](gecko/persistent/final_t10000__control.png) | [10%](gecko/persistent/final_t10000__noise_0p1.png) / [25%](gecko/persistent/final_t10000__noise_0p25.png) | [Leg](gecko/persistent/final_t10000__erase_leg.png) / [Head](gecko/persistent/final_t10000__erase_head.png) / [Tail](gecko/persistent/final_t10000__erase_tail.png) / [Torso](gecko/persistent/final_t10000__erase_torso.png) |
| Gecko | Growing NCA + restore | [Control](gecko/growing_restore/final_t10000__control.png) | [10%](gecko/growing_restore/final_t10000__noise_0p1.png) / [25%](gecko/growing_restore/final_t10000__noise_0p25.png) | [Leg](gecko/growing_restore/final_t10000__erase_leg.png) / [Head](gecko/growing_restore/final_t10000__erase_head.png) / [Tail](gecko/growing_restore/final_t10000__erase_tail.png) / [Torso](gecko/growing_restore/final_t10000__erase_torso.png) |
| Butterfly | Persistent NCA | [Control](butterfly/persistent/final_t10000__control.png) | [10%](butterfly/persistent/final_t10000__noise_0p1.png) / [25%](butterfly/persistent/final_t10000__noise_0p25.png) | [Upper-left wing](butterfly/persistent/final_t10000__erase_upper_left_wing.png) / [Upper-right wing](butterfly/persistent/final_t10000__erase_upper_right_wing.png) / [Lower-left wing](butterfly/persistent/final_t10000__erase_lower_left_wing.png) / [Central body](butterfly/persistent/final_t10000__erase_central_body.png) |
| Butterfly | Growing NCA + restore | [Control](butterfly/growing_restore/final_t10000__control.png) | [10%](butterfly/growing_restore/final_t10000__noise_0p1.png) / [25%](butterfly/growing_restore/final_t10000__noise_0p25.png) | [Upper-left wing](butterfly/growing_restore/final_t10000__erase_upper_left_wing.png) / [Upper-right wing](butterfly/growing_restore/final_t10000__erase_upper_right_wing.png) / [Lower-left wing](butterfly/growing_restore/final_t10000__erase_lower_left_wing.png) / [Central body](butterfly/growing_restore/final_t10000__erase_central_body.png) |

Regenerate them from the recorded runs with `PYTHONPATH=src .venv/bin/python -m scripts.experiment_2 final-snapshots`.

## Experimental Protocol

- Both models use 16 channels: four visible RGBA and 12 hidden channels, on a 72 x 72 substrate.
- Persistent NCA evolves under its learned update rule. Growing NCA restores hidden channels 10% toward the original mature reference after every update, over the entire substrate including background; RGBA is not directly restored.
- Time zero is target attainment. Perturbations occur once at step 500, and trajectories continue through step 10,000 with stochastic cell-update probability 0.5. Conditions within each replica share the continuation update masks.
- Conditions: unperturbed control, hidden Gaussian noise at 10% and 25%, and four anatomical erasures. Noise acts on hidden channels inside the target alpha mask; amplitudes use the pre-pulse per-channel RMS. Erasure zeros all 16 channels in the selected region.
- Gecko erasures affect leg, head, tail and torso, removing 50 target pixels each (about 9.84%); the selected leg region is completely removed. Butterfly erasures affect upper-left, upper-right and lower-left wing regions, plus the central body, removing 60 target pixels each (about 9.97%). The obsolete lower-right-wing condition is not published.


## Reading the Results

**Morphological stability.** Global raw RGBA MSE and alpha-mask IoU are measured against the target image, including background. Lines show medians across finite replicas; shaded regions are the 25th-75th percentiles (IQR). The vertical dashed line marks step 500.

**Hidden deviation.** RMS distance uses all hidden-state values and compares a perturbed trajectory with its own paired unperturbed control at the same step. Zero means agreement with that control, not necessarily recovery of the target morphology. Raw hidden distances can have different scales across trained models.

**PCA.** The basis is fitted separately per model and replica using only hidden reference states before the pulse. Steps 250-374 fit the basis and channel RMS scales; steps 375-499 provide held-out residual diagnostics. All conditions of that model/replica share the same basis.

**Snapshots.** These are actual RGBA frames from the selected replica, not average or median images. The column labelled `t=500, pre` precedes the intervention; `t=500` is immediately after it.

**Recovery statistics.** Post-pulse morphology evaluation requires MSE <= 0.001, alpha IoU >= 0.95, and area ratio between 0.9 and 1.1. After an exit, sustained recovery requires 20 consecutive target states and at least 95% of the final 200 steps inside the target regime. Never-exited trajectories are reported separately. The CSV column `median_recovery_delay_after_exit` measures delay from the pulse among trajectories that exited and recovered, not delay from the first exit. Unrecovered trajectories are not assigned zero recovery time.

Paired hidden return requires RMS distance <= 10% of the initial pulse distance for 20 consecutive steps and at least 95% of the final 200 steps below that threshold. It is undefined for zero initial distance, including the unperturbed control. This tests return toward the paired trajectory, not proof of return to a mathematical attractor.

**Shift-tolerant final comparisons.** At step 10,000 the saved RGBA frame of each branch is compared with the control of the same replica, and with the target. A branch is moved by the integer translation, within ±3 cells on both axes, that maximizes the alpha-mask IoU (alpha > 0.1). Translations pad with zeros and never wrap around; among equal IoUs the shortest shift wins, so every control keeps the shift (0, 0) and IoU 1.

| Column | Definition |
| --- | --- |
| `final_rgba_saved` | The final RGBA frame is saved; eligibility for `matches_control` |
| `iou_control_raw` | IoU with the control mask without translation |
| `iou_control_shifted`, `shift_dy`, `shift_dx` | Best IoU with the control mask and the translation applied to the branch |
| `area_ratio_control` | Alive cells of the branch / alive cells of the control, before translation |
| `matches_control` | `iou_control_shifted` >= 0.95 and abs(`area_ratio_control` - 1) <= 0.10; numerically diverged branches do not match |
| `shift_cells_off_grid` | Alive cells pushed off the grid by the control translation |
| `body_shift_dy`, `body_shift_dx`, `body_iou_shifted` | Translation that best aligns the state with the target mask T, and the resulting IoU |
| `body_coverage` | Alive cells inside T / cells of T, after the body translation |
| `body_rgba_mse` | RGBA MSE over the cells of T after the body translation |
| `outside_area` | Alive cells outside T / cells of T, after the body translation |
| `body_cells_off_grid` | Alive cells pushed off the grid by the body translation |

A positive off-grid count means that tissue reaches the border, so the translation partly discards it and `outside_area` is a lower bound; this happens mostly for butterfly. Hidden channels are not saved at step 10,000, so there is no shifted hidden-state comparison. `analyze` adds these columns from the local archives without simulation.

## Supporting Files

- `recovery_summary.csv`: endpoint-specific eligible counts, successes, numerical failures, recovery fractions with 95% Wilson intervals, and conditional recovery delays. Empty or `nan` values can indicate no eligible trajectories. The `matches_control` rows, at the end of the file, count replicas whose final RGBA was saved (30 per model and branch); they have no paired model comparison.
- `paired_model_comparison.csv`: Growing-minus-Persistent success fractions on matched eligible rollout IDs, with 95% intervals from 5,000 paired bootstrap samples. No p-values are reported. Morphologies are not pooled.
- `recovery_by_replica.csv`: individual rollout recovery outcomes and final metrics. The columns from `final_rgba_saved` onward are the shift-tolerant final-state comparisons described above.
- `figure_replicas.csv`: the three selected illustrative replicas for each model.
- PCA coordinate and explained-variance CSVs accompany each selected replica's figures.

Original analysis settings, calibration, exclusions, run provenance and replica
metadata remain local. Only images, analysis CSVs and this index are published.
