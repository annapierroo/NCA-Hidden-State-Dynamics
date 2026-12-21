# The Role of Hidden States in Morphological Stability, Recovery, and Reorganization in a Neural Cellular Automaton

Anna Pierro, Benedikt Hartl, Léo Pio-Lopez, Michael Levin, Stefano Nichele

We investigate how hidden cellular states contribute to morphological stability
and recovery in Neural Cellular Automata. Using trained models, we manipulate
these internal states and observe how visible patterns evolve over time.

A Growing NCA is trained to reach its target, not to stay there, so its pattern
can degrade when the rollout continues. Holding or replacing the hidden channels
while RGBA evolves freely lets us ask whether they carry the information needed to
maintain a morphology, to recover it after damage, and to specify its parts.

## Experiment 1: Controlling Hidden States

**Can we preserve a mature morphology by intervening on its hidden states?**

We study four morphologies: **gecko, butterfly, planaria, and spider**. We compare
eight conditions in Growing NCA:

- Unperturbed control.
- Global hidden-state freezing.
- Hidden-state freezing inside the fixed target-alpha mask only.
- Partial freezing of the first six of twelve hidden channels.
- Continuous restoration toward the mature hidden state, with beta = 0.1.
- Hard reset to the mature hidden state every 150 steps.
- Continuous restoration toward the development-step-16 hidden state, with beta = 0.1.
- Hard reset to the development-step-16 hidden state every 150 steps.

Restoration moves hidden values toward a fixed recorded reference after each
update. Visible RGBA channels remain free to evolve. We examine morphological
metrics, hidden and visible channel activity, snapshots, and full-state PCA.

## Experiment 2: Persistence and Recovery

**Does persistence-oriented training produce more robust dynamics than external
hidden-state restoration?**

We compare **Persistent NCA** with **Growing NCA using continuous mature
hidden-state restoration at beta = 0.1**, for gecko and butterfly.

At step 500 after target attainment, we apply hidden-state Gaussian noise at
10% or 25%, or anatomically localized erasure. Gecko erasures affect one leg,
the head, tail, or torso. Butterfly erasures affect the upper-left, upper-right,
or lower-left wing, or the central body. We also retain an unperturbed control.

We distinguish target-morphology recovery from agreement with the time-matched
unperturbed control. We examine MSE, alpha-mask IoU, hidden-state RMS distances,
hidden-only PCA trajectories, and visual snapshots. Growing restoration acts
over the entire grid, including the background; RGBA is not directly restored.

## Experiment 3: Spatial Hidden-State Manipulations

**Can hidden states from one anatomical region guide the formation of another?**

We compare Persistent NCA and Growing NCA with mature hidden-state restoration
at beta = 0.1, for **gecko and planaria**. We study two manipulations:

- **Transplant:** we erase a region in all channels and insert hidden states
  from another region of the same mature replica. For gecko, we replace leg
  with tail, head with leg, and tail with head. For planaria, we exchange head
  and tail in separate conditions.
- **Insertion:** we copy hidden states into background adjacent to the existing
  tail, adding a second tail for gecko or a second head for planaria. We remove
  no tissue. Both insertions have two donor pixels sharing an edge with the target.

Donor copies keep their original orientation and size. We never copy donor RGBA.
We freeze the inserted hidden values for 300 steps. After release, Growing NCA
restores toward donor hidden values inside the graft and the original mature
reference everywhere else. Persistent NCA compares free release with local
donor restoration at beta = 0.1. We include an unperturbed control for each model.

We compare morphology metrics against the original target and an analytical
composite, alongside snapshots. The composite is used only for evaluation, not
as visible input; copying hidden states does not guarantee the intended anatomy.

## Shared Protocol

We follow 30 stochastic rollouts per condition. Experiments 1 and 2 run for
10,000 steps after target attainment; the published Experiment 3 runs follow
6,000 steps after manipulation of the mature state. Conditions share the same
mature starting state and stochastic update sequence within each model and
replica. There is one checkpoint per model and morphology: these are repeated
evaluations of fixed checkpoints, not independently trained models. We do not
provide a dependency lockfile, so exact numerical agreement across software
versions and devices is not guaranteed. Pillow must stay below version 13, which
resizes the targets differently and changes the Experiment 3 masks.

We summarize rollout variability with medians and percentile bands. Numerically
invalid trajectories terminate without zero imputation. PCA projections describe
observed geometry; they do not establish a mathematical attractor.

## Interactive results

The three experiments are available as an interactive page:
**https://annapierroo.github.io/NCA-Hidden-State-Dynamics/**

The page contains live rollout viewers for each experiment, together with the summary tables and the
supplementary figures of the study. The viewers run the trained checkpoints in the browser (the update rule is
re-implemented in JavaScript, `docs/nca.js`), so any combination of morphology, model and intervention can be
simulated step by step. They are illustrations of single stochastic realizations; the tables report the 30
evaluation replicates of the study. Two differences from the evaluation pipeline apply: the mature state is taken
after 80 development steps, and the random numbers are not those of the PyTorch runs.

To rebuild the page from the published results and checkpoints:

```bash
python -m pip install -e ".[analysis,site]"
python scripts/build_site_data.py   --repo . --out docs   # tables from results/**/*.csv
python scripts/build_site_images.py --repo . --out docs   # figures converted to WebP
python scripts/build_sim_data.py    --repo . --out docs   # checkpoints (base64), masks and graft plans
python -m http.server --directory docs 8000               # open http://127.0.0.1:8000
```

## Explore the Experiments

- [Experiment 1: figures, protocol, and analysis tables](results/experiment_1/INDEX.md)
- [Experiment 2: figures, protocol, and analysis tables](results/experiment_2/INDEX.md)
- [Experiment 3: transplant, insertion, and analysis tables](results/experiment_3/INDEX.md)

Our NCA baseline follows [Growing Neural Cellular Automata](https://distill.pub/2020/growing-ca/).
Upstream implementations and their licenses are preserved under `vendor/`.

## Run the Experiments

Use Python 3.11 or newer and install the analysis dependencies:

```bash
python -m venv .venv
.venv/bin/python -m pip install -e ".[analysis]"
```

We use RGBA targets at `data/<morphology>.png`, Growing checkpoints at
`checkpoints/growing/<morphology>/model.pt`, and Persistent checkpoints at
`checkpoints/persistent/<morphology>/model.pt`. These commands evaluate existing
models; they do not train them. Device selection is automatic.

```bash
# Experiment 1: all four morphologies, 30 paired rollouts
PYTHONPATH=src .venv/bin/python -m scripts.experiment_1 run --replicates 30
PYTHONPATH=src .venv/bin/python -m scripts.experiment_1 plot
PYTHONPATH=src .venv/bin/python -m scripts.experiment_1 attractor

# Experiment 2: gecko and butterfly, 30 rollouts per model
PYTHONPATH=src .venv/bin/python -m scripts.experiment_2 run --replicates 30
PYTHONPATH=src .venv/bin/python -m scripts.experiment_2 attractor
PYTHONPATH=src .venv/bin/python -m scripts.experiment_2 compare-control

# Experiment 3: gecko and planaria, both models, 30 rollouts
PYTHONPATH=src .venv/bin/python -m scripts.experiment_3 run \
  --manipulation transplant --replicates 30 --horizon 6000
PYTHONPATH=src .venv/bin/python -m scripts.experiment_3 run \
  --manipulation insertion --replicates 30 --horizon 6000
```

Final-state metrics computed from saved archives, without simulation:

```bash
# Experiment 1: body coverage, RGBA MSE and outside area after alignment to the target
PYTHONPATH=src .venv/bin/python -m scripts.experiment_1 body-metrics --output-root results/experiment_1
# Experiment 3: IoU between original and composite targets (no-effect reference)
PYTHONPATH=src .venv/bin/python -m scripts.experiment_3 no-effect
```

We write outputs to `reports/experiment_1`, `reports/experiment_2`, and
`reports/experiment_3/{transplant,insertion}`. For completed runs, skip `run` to
regenerate analyses from local archives. Experiment 1 PCA replays the selected
trajectories; Experiment 2 control comparisons may replay missing data.
Experiment 3 uses `plot --manipulation transplant` or `plot --manipulation insertion`.
Add `--morphologies` followed by names to process a subset. PCA figures use
representative replicas by default; population statistics use all included rollouts.

The run archives are not in the repository. The PCA command in
[results/experiment_1/INDEX.md](results/experiment_1/INDEX.md) reads them from
`reports/experiment_1`, so it works only after executing `run` or copying the
archives there.

## Tests

The tests use small synthetic models and do not repeat the published runs:

```bash
.venv/bin/python -m pip install -e ".[analysis,dev]"
.venv/bin/python -m pytest tests
```

## Repository layout

| Path | Content |
| --- | --- |
| `src/latent_nca/` | shared library code (see below) |
| `scripts/` | experiment runners (`experiment_1/2/3.py`) and the site build scripts |
| `configs/` | experiment configurations |
| `data/` | RGBA target images |
| `checkpoints/` | trained Growing and Persistent NCA checkpoints used by the experiments |
| `results/` | published figures, CSV tables and per-experiment indexes |
| `docs/` | interactive page (GitHub Pages) |
| `tests/` | unit tests on small synthetic models |
| `vendor/` | upstream Growing NCA implementation (git submodule) |

The experiment scripts contain the protocol of each experiment; the code they share lives in
`src/latent_nca/`:

| Module | Content |
| --- | --- |
| `models/`, `training/` | Growing NCA model, checkpoints and the Growing/Persistent training loops |
| `data/` | target images, device selection and control of the random streams |
| `evaluation/` | morphology metrics, the calibrated target regime, channel distances, event times, shift-tolerant mask alignment |
| `paired_systems.py` | Persistent vs. restored Growing NCA: settings, calibration, development to target |
| `anatomy.py` | anatomical regions of the targets and the localized erasures of Experiment 2 |
| `grafting.py` | transplant and insertion geometry of Experiment 3 |
| `plotting.py`, `artifacts.py` | figure helpers; atomic JSON/NPZ writers and file hashes |
