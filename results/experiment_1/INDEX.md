# Experiment 1 Results

Can hidden-state interventions preserve a mature Growing NCA morphology?

## Figures

Each morphology has 30 paired stochastic rollout replicas. A replica uses the
same mature initial state and continuation seed for all eight conditions. These
are not independently trained models; the four morphologies are not pooled.

| Morphology | Population Metrics | Channel Dynamics | Representative Snapshots |
| --- | --- | --- | --- |
| Gecko | [MSE, IoU, area](gecko/core_morphology_metrics.png) | [Hidden](gecko/hidden_channel_dynamics.png) / [RGBA](gecko/visible_channel_dynamics.png) | [Replica 014](gecko/morphology_snapshots.png) |
| Butterfly | [MSE, IoU, area](butterfly/core_morphology_metrics.png) | [Hidden](butterfly/hidden_channel_dynamics.png) / [RGBA](butterfly/visible_channel_dynamics.png) | [Replica 028](butterfly/morphology_snapshots.png) |
| Planaria | [MSE, IoU, area](planaria/core_morphology_metrics.png) | [Hidden](planaria/hidden_channel_dynamics.png) / [RGBA](planaria/visible_channel_dynamics.png) | [Replica 025](planaria/morphology_snapshots.png) |
| Spider | [MSE, IoU, area](spider/core_morphology_metrics.png) | [Hidden](spider/hidden_channel_dynamics.png) / [RGBA](spider/visible_channel_dynamics.png) | [Replica 007](spider/morphology_snapshots.png) |

Each morphology folder also contains `development_to_target.png` and a
`final_t10000__<condition>.png` gallery for every condition, showing all 30 replicas.

## Conditions

Visible RGBA channels always follow the learned NCA rule. Interventions affect
hidden channels only, after each natural update. Except for target-only freezing,
they operate on the complete substrate, including background.

| Identifier | Intervention |
| --- | --- |
| `baseline` | Unconstrained control. |
| `hidden_freeze` | Reset all hidden channels to their mature values after every update. |
| `hidden_freeze_morphology` | Reset all hidden channels only inside the fixed target-alpha mask. Background hidden channels remain free. |
| `hidden_freeze_first_6` | Reset the first six of the twelve hidden channels to their mature values. |
| `restore_beta_0p1` | Move hidden values 10% toward the fixed mature reference after every update. |
| `periodic_reset_150` | Hard reset to the mature hidden reference every 150 updates. |
| `restore_development_step_16_beta_0p1` | Continuous 10% restoration toward this replica's development-step-16 hidden state. |
| `restore_development_step_16_period_150` | Hard reset to the development-step-16 hidden state every 150 updates. |

## Protocol and Interpretation

- One pretrained Growing NCA checkpoint per morphology: four RGBA and twelve hidden channels.
- Target-regime calibration: 32 independent post-training developments, sampled at steps 64-96; acceptance quantile 0.95 and alpha threshold 0.1.
- Maturity: five consecutive states inside the calibrated MSE, IoU and area-ratio bounds. Plot time zero is target attainment.
- Evaluation: 10,000 further updates, cell-update probability 0.5. Sustained failure starts at the first of ten consecutive out-of-regime states.
- Complete NCA states and measurements are checked for numerical validity. After NaN/Inf, the corresponding branch ends permanently; unavailable values are not replaced with zeros.
- Core curves: finite-only median, dark 25th-75th percentile band and light 5th-95th percentile band. These describe rollout variability, not confidence intervals. A curve ends when no valid replicas remain.
- Dashed MSE/IoU lines and the area-ratio band show calibrated target-regime bounds. Target-region MSE has no separately calibrated threshold.
- Channel heatmaps: per-channel median relative-L2 deviation from the mature state and consecutive-step RMS activity, over the whole grid. Color limits are logarithmic and clipped; gray indicates missing data, not inactivity.
- Snapshots: saved frames from one actual paired replica nearest the joint median trajectories, not averaged images and not a new simulation replay. Each row uses the same replica. Snapshot colors are display-clipped; quantitative MSE uses raw RGBA.
- Final galleries: saved states at step 10,000; `Numerically diverged` means that branch no longer has a finite valid state.

Numerically large MPS states use CPU float64 reductions only after a native-dtype
CPU transfer. This preserves the corrected measurement procedure without changing
the learned NCA update rule, intervention strengths or seeds.

## Supporting Data

Each morphology contains:

- `conditions.csv` and `per_run_summary.csv`: eight conditions and 240 condition-by-replica summaries, including seeds, failures and final metrics.
- `representative_selection.csv`: selection scores for all 30 replicas.
- `core_morphology_metrics_n_valid.csv`: the number of valid replicas contributing to each metric over time.
- `body_outside_metrics.csv`: final-state morphology inside and outside the target silhouette, one row per replica and condition (240 rows). It is computed from the saved RGBA snapshots at step 10,000 and leaves `per_run_summary.csv` unchanged.

### Final Morphology Inside and Outside the Target

`body_outside_metrics.csv` first aligns the final state with the target mask T
(alpha > 0.1) by the integer translation, within ±3 cells on both axes, that
maximizes their IoU. Translations pad with zeros, so tissue moved past the border
leaves the grid; among equal IoUs the shortest shift wins. Columns:

| Column | Definition |
| --- | --- |
| `body_shift_dy`, `body_shift_dx` | Translation applied to the state, in cells (rows, columns) |
| `body_iou_shifted` | Alpha-mask IoU with T after the shift |
| `body_coverage` | Alive cells inside T / cells of T |
| `body_rgba_mse` | RGBA MSE over the cells of T, as `final_target_region_mse` but after the shift |
| `outside_area` | Alive cells outside T / cells of T |
| `body_cells_off_grid` | Alive cells pushed off the grid by the shift |

Missing values mark numerically diverged rollouts. With a zero shift,
`body_iou_shifted` and `body_rgba_mse` equal `final_alpha_iou` and
`final_target_region_mse` up to float32 precision. When the final tissue reaches
the border of the grid, as in most butterfly, planaria and spider conditions,
the best shift sits at the ±3 limit and removes part of that tissue
(`body_cells_off_grid` > 0): the alignment then has no anatomical meaning and
`outside_area` underestimates the overgrowth. Regenerate the file from the local
archives with
`PYTHONPATH=src .venv/bin/python -m scripts.experiment_1 body-metrics --output-root results/experiment_1`.

The published bundle contains images and analysis CSVs. Original configurations,
calibrated thresholds, run metadata and export manifests remain local rather
than exposing local machine paths in this viewing bundle.

Raw `.npz`/`.pt` trajectories and intermediate caches remain local. This is a
viewing and interpretation bundle, not a complete raw-data deposit.

## Updated PCA

All three PCA figures include the eight current conditions and use the same
representative replica selected for each morphology's snapshots.

| Morphology | Replica | Target-Regime Reference PCA | Pairwise PCA (2D) | Pairwise PCA (3D) |
| --- | --- | --- | --- | --- |
| Gecko | 014 | [Reference](gecko/attractor_analysis/replicate_014/reference_pca_trajectories.png) | [2D](gecko/attractor_analysis/replicate_014/pairwise_pca_trajectories.png) | [3D](gecko/attractor_analysis/replicate_014/pairwise_pca_3d.png) |
| Butterfly | 028 | [Reference](butterfly/attractor_analysis/replicate_028/reference_pca_trajectories.png) | [2D](butterfly/attractor_analysis/replicate_028/pairwise_pca_trajectories.png) | [3D](butterfly/attractor_analysis/replicate_028/pairwise_pca_3d.png) |
| Planaria | 025 | [Reference](planaria/attractor_analysis/replicate_025/reference_pca_trajectories.png) | [2D](planaria/attractor_analysis/replicate_025/pairwise_pca_trajectories.png) | [3D](planaria/attractor_analysis/replicate_025/pairwise_pca_3d.png) |
| Spider | 007 | [Reference](spider/attractor_analysis/replicate_007/reference_pca_trajectories.png) | [2D](spider/attractor_analysis/replicate_007/pairwise_pca_trajectories.png) | [3D](spider/attractor_analysis/replicate_007/pairwise_pca_3d.png) |

- These are full-state PCA projections: all sixteen NCA channels, including RGBA,
  over the complete grid and background. They are not hidden-only PCA.
- Reference PCA uses the 30 mature states plus the selected control trajectory
  while it remains inside the target regime. All conditions share this basis.
- Pairwise PCA is fitted separately for each condition and its paired control.
  Its axes and explained-variance percentages are not directly comparable between
  conditions or morphologies. Percentages are shown on the plot axes.
- Each figure represents one paired rollout, not an aggregate over 30 replicas.
  PCA trajectories were replayed from the saved mature states using the original
  device, environment and seeds. All replayed first sustained morphology-failure
  steps match their source-run markers.
- Each PCA folder includes CSVs for the reference and pairwise PCA coordinates
  and explained variance, alongside the three figures. Original metadata,
  fitted PCA models and binary coordinate archives remain local. PCA geometry
  alone does not prove a mathematical attractor.

This command regenerates these full-state PCA results from the local archives:

```bash
PYTHONPATH=src .venv/bin/python -m scripts.experiment_1 attractor \
  --results-root reports/experiment_1 \
  --morphologies gecko butterfly planaria spider \
  --crop-size 0 \
  --record-every 10 \
  --analysis-name temporal_full_state
```

Original outputs are written under
`<morphology>/analysis/attractor/temporal_full_state/replicate_NNN/`; the publication
copies are linked above under `attractor_analysis/replicate_NNN/`.
