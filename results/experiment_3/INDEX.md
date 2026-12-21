# Experiment 3 Results

Can spatially transplanted hidden states guide the development of a different
anatomical structure in a mature NCA?

This bundle contains results from [Experiment 3](../../scripts/experiment_3.py)
for gecko and planaria, using Persistent NCA and Growing NCA with hidden-state
restoration. Each condition has 30 stochastic rollout replicas from one trained
checkpoint per model and morphology. These are rollout replicas, not independent
trainings. The two manipulations are **transplant** and **insertion**.

## Browse the Results

| Manipulation | Morphology | Population Curves | Snapshots | Summary CSV | Horizon |
| --- | --- | --- | --- | --- | --- |
| Transplant | Gecko | [Metrics](transplant/gecko/analysis/morphology_metrics.png) | [Persistent](transplant/gecko/analysis/persistent/) / [Growing](transplant/gecko/analysis/growing_restore/) | [CSV](transplant/gecko/analysis/per_run_summary.csv) | 6,000 |
| Transplant | Planaria | [Metrics](transplant/planaria/analysis/morphology_metrics.png) | [Persistent](transplant/planaria/analysis/persistent/) / [Growing](transplant/planaria/analysis/growing_restore/) | [CSV](transplant/planaria/analysis/per_run_summary.csv) | 6,000 |
| Insertion | Gecko | [Metrics](insertion/gecko/analysis/morphology_metrics.png) | [Persistent](insertion/gecko/analysis/persistent/) / [Growing](insertion/gecko/analysis/growing_restore/) | [CSV](insertion/gecko/analysis/per_run_summary.csv) | 6,000 |
| Insertion | Planaria | [Metrics](insertion/planaria/analysis/morphology_metrics.png) | [Persistent](insertion/planaria/analysis/persistent/) / [Growing](insertion/planaria/analysis/growing_restore/) | [CSV](insertion/planaria/analysis/per_run_summary.csv) | 6,000 |

Each dataset also contains an anatomical preview, its original `manifest.json`
and `calibration.json`. The manifest records the precise conditions, geometry,
checkpoint hashes, seeds and numerical environment.

## Final Populations

Final RGBA state of all 30 replicas at step 6,000, one figure per model and condition, drawn from snapshots saved during the runs. For Persistent NCA each graft has two figures: free evolution after the freeze and local restoration (beta = 0.1) inside the graft footprint. A replica that diverged numerically or never reached the target would be marked in its panel; none did.

| Manipulation | Morphology | Model | Control | Grafted conditions |
| --- | --- | --- | --- | --- |
| Transplant | Gecko | Persistent NCA | [Control](transplant/gecko/analysis/persistent/final_t6000__control.png) | Leg from tail: [free](transplant/gecko/analysis/persistent/final_t6000__transplant_leg_from_tail.png) / [local restore](transplant/gecko/analysis/persistent/final_t6000__transplant_leg_from_tail_local_restore.png); Head from leg: [free](transplant/gecko/analysis/persistent/final_t6000__transplant_head_from_leg.png) / [local restore](transplant/gecko/analysis/persistent/final_t6000__transplant_head_from_leg_local_restore.png); Tail from head: [free](transplant/gecko/analysis/persistent/final_t6000__transplant_tail_from_head.png) / [local restore](transplant/gecko/analysis/persistent/final_t6000__transplant_tail_from_head_local_restore.png) |
| Transplant | Gecko | Growing NCA + restore | [Control](transplant/gecko/analysis/growing_restore/final_t6000__control.png) | [Leg from tail](transplant/gecko/analysis/growing_restore/final_t6000__transplant_leg_from_tail.png) / [Head from leg](transplant/gecko/analysis/growing_restore/final_t6000__transplant_head_from_leg.png) / [Tail from head](transplant/gecko/analysis/growing_restore/final_t6000__transplant_tail_from_head.png) |
| Transplant | Planaria | Persistent NCA | [Control](transplant/planaria/analysis/persistent/final_t6000__control.png) | Head from tail: [free](transplant/planaria/analysis/persistent/final_t6000__transplant_head_from_tail.png) / [local restore](transplant/planaria/analysis/persistent/final_t6000__transplant_head_from_tail_local_restore.png); Tail from head: [free](transplant/planaria/analysis/persistent/final_t6000__transplant_tail_from_head.png) / [local restore](transplant/planaria/analysis/persistent/final_t6000__transplant_tail_from_head_local_restore.png) |
| Transplant | Planaria | Growing NCA + restore | [Control](transplant/planaria/analysis/growing_restore/final_t6000__control.png) | [Head from tail](transplant/planaria/analysis/growing_restore/final_t6000__transplant_head_from_tail.png) / [Tail from head](transplant/planaria/analysis/growing_restore/final_t6000__transplant_tail_from_head.png) |
| Insertion | Gecko | Persistent NCA | [Control](insertion/gecko/analysis/persistent/final_t6000__control.png) | Second tail: [free](insertion/gecko/analysis/persistent/final_t6000__insert_tail.png) / [local restore](insertion/gecko/analysis/persistent/final_t6000__insert_tail_local_restore.png) |
| Insertion | Gecko | Growing NCA + restore | [Control](insertion/gecko/analysis/growing_restore/final_t6000__control.png) | [Second tail](insertion/gecko/analysis/growing_restore/final_t6000__insert_tail.png) |
| Insertion | Planaria | Persistent NCA | [Control](insertion/planaria/analysis/persistent/final_t6000__control.png) | Second head: [free](insertion/planaria/analysis/persistent/final_t6000__insert_head.png) / [local restore](insertion/planaria/analysis/persistent/final_t6000__insert_head_local_restore.png) |
| Insertion | Planaria | Growing NCA + restore | [Control](insertion/planaria/analysis/growing_restore/final_t6000__control.png) | [Second head](insertion/planaria/analysis/growing_restore/final_t6000__insert_head.png) |

## Protocol

- Development starts from the model's seed and ends after five consecutive
  states meet the calibrated target-regime criteria. Manipulation time zero
  starts from this mature state, with its hidden reference held fixed.
- Models have four visible RGBA and twelve hidden channels. Conditions within a
  model and replica share the mature state and stochastic continuation seed;
  cells update with probability 0.5.
- Transplant erases all channels in one anatomical region and copies hidden
  vectors from a different region of the same mature state. Each copy keeps
  its original orientation and size and is translated using integer grid
  coordinates, without overlapping retained foreground. Donor RGBA is never
  copied. Gecko: leg from tail, head from leg, tail from head. Planaria: head
  from tail and tail from head.
- Insertion copies hidden vectors into a previously empty region attached to
  the end of the existing tail, without erasing tissue or directly changing
  RGBA: a second tail below the gecko tail and a second head after the planaria
  tail. Both insertions have two donor cells sharing an edge with the original
  target; diagonal contacts are not included in this count.
- Transplanted or inserted hidden vectors are frozen through updates 1-300.
  The remaining state evolves according to the model and restoration condition.
- Growing NCA applies beta = 0.1 to all hidden channels over the entire grid
  after every update. During freezing, the graft values override restoration
  inside its footprint. After release, donor hidden vectors become the restore
  reference inside the footprint; the original mature reference is retained
  everywhere else, including background.
- Persistent NCA compares free evolution after freezing with beta = 0.1
  restoration only inside the graft footprint. Both manipulations include
  these two conditions and an unperturbed control. No global restoration is
  applied to Persistent NCA.
- Planaria anatomical masks are longitudinal thirds of the target foreground.
  Copying donor hidden vectors does not guarantee reconstruction of the donor
  anatomy. The model's alpha-based living mask remains unchanged.

## Reading the Figures

Population curves show median and interquartile range across finite replicas.
MSE uses raw RGBA; images are clipped for display. The vertical dashed line marks
the end of the 300-step freeze. Numerically invalid branches terminate and their
unavailable measurements are not replaced with zeros.

The four panels compare RGBA MSE and alpha-mask IoU against the original target
and against an analytical composite with the donor anatomy. The composite is an
evaluation image only; it is never supplied as visible state to the NCA.

Each model has three snapshot figures selected by proximity of the control's
time-averaged MSE to the median control value. They show actual individual
replicas, not averaged images. All conditions in a figure use the same replica.

The CSVs include final MSE, IoU, area ratio, target retention, ectopic growth,
numerical-failure step, first sustained target-regime entry, and the fraction of
the final 200 steps within that regime. Sustained entry requires 20 consecutive
states satisfying the calibrated original-target criteria. An empty final metric
indicates an unavailable numerically valid endpoint, not a zero error.

## No-Effect Reference

[no_effect_iou.csv](no_effect_iou.csv) gives, for every manipulation, the
alpha-mask IoU between the original target and the analytical composite target.
It is the IoU with the composite of a state that kept the original morphology,
as if the manipulation had no effect. `removed_cells` counts the wound cells
erased from the target and `copied_cells` the donor cells; `target_cells` and
`composite_cells` are the alive cells (alpha > 0.1) of each mask. It needs no
simulation and is not part of `export_manifest.json`:

```bash
PYTHONPATH=src:. .venv/bin/python -m scripts.experiment_3 no-effect
```

The command stops if Pillow 13 or newer is installed, because Pillow 13 changes
the resized targets and the masks.

## Reproduce the Runs

Use the existing Growing and Persistent checkpoints for both morphologies and
install the project's `analysis` dependencies. Run from the project root:

```bash
PYTHONPATH=src:. .venv/bin/python -m scripts.experiment_3 run \
  --manipulation transplant --morphologies gecko planaria \
  --replicates 30 --horizon 6000 --freeze-steps 300

PYTHONPATH=src:. .venv/bin/python -m scripts.experiment_3 run \
  --manipulation insertion --morphologies gecko planaria \
  --replicates 30 --horizon 6000 --freeze-steps 300
```

The default destinations are `reports/experiment_3/transplant` and
`reports/experiment_3/insertion`. Completed compatible replicas are reused.
Use `preview` to inspect masks, `plot` to regenerate figures and `final-snapshots`
for the final-population figures, all without running the simulations again and
selecting the same `--manipulation`.

The publication files are byte-for-byte copies of existing local outputs.
[export_manifest.json](export_manifest.json) records their sizes and SHA-256
hashes. Raw trajectory archives and checkpoints remain outside this bundle;
no training or simulation was rerun to publish these results.
