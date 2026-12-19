# VLA + World-Action Model for Simulated Robotic Manipulation

> **Status:** Research/engineering project in progress. Results are intentionally not claimed until runs are complete and logged. Replace all `TODO` entries with measured results before using this repo as evidence in an application.

A reproducible, simulation-first study of language-conditioned robot actions and predictive action-conditioned world models. The project is designed to test whether a compact vision-language backbone plus a learned action head can follow manipulation instructions, and whether predicting future observations helps rank candidate action chunks.

## Research questions

1. Can parameter-efficient adaptation of a compact pretrained vision-language model improve task success over its frozen-backbone counterpart?
2. Does chunked action prediction help compared with single-step regression?
3. Does an action-conditioned latent dynamics model improve candidate action selection over a policy/action head alone?
4. What transfers between two action-space configurations when each is explicitly conditioned and evaluated separately?

## Scope and honesty

This repository is **not** a claim of a production-ready robot controller or state-of-the-art result. Start with a single simulator/task suite and one embodiment. Add a second action-space configuration only after the first has a reliable baseline. Do not describe simulated results as real-robot performance. Cite the exact dataset, model, simulator version, licenses, split, and baseline used in every report.

## Proposed system

```text
RGB observation + language instruction
                │
     Vision-language backbone
  (frozen baseline → optional LoRA)
                │ pooled/selected hidden state
       ┌────────┴─────────┐
       │                  │
 action chunk head   future-latent predictor
       │                  │
 action-space adapter  candidate scoring
       └────────┬─────────┘
                ▼
     simulator execution + evaluation
```

The initial implementation uses a small, inspectable action head and world-model module so the training/evaluation loop can be validated before integrating a large pretrained VLM. Backbone integration is a later milestone and must respect model and dataset licenses.

## Repository layout

```text
configs/             experiment configurations
src/models/          action head and predictive dynamics modules
src/data/            dataset interfaces / transforms
src/utils/           seeding and experiment helpers
scripts/             training and evaluation entry points
reports/             run summaries, ablations, limitations
```

## Quick start

The starter skeleton requires Python 3.10+ and PyTorch. Simulator and dataset integrations are deliberately separate because installation details vary by operating system and benchmark release.

```bash
python -m venv .venv
source .venv/bin/activate             # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/smoke_test.py
```

After integrating a supported dataset/simulator adapter, document its installation and license here, then run:

```bash
python scripts/train.py --config configs/smoke.yaml
python scripts/evaluate.py --checkpoint runs/<run-id>/best.pt
```

At present, the smoke test only validates model shapes and training mechanics; it does not demonstrate robot-task performance.

## Experiment protocol

- Fix and record Python, PyTorch, simulator, dataset and model versions.
- Use explicit train/validation/test task splits; avoid tuning on the test set.
- Record seed, config, commit SHA, data version, and checkpoint hash per run.
- Report mean and standard deviation across at least 3 seeds for final comparisons where compute permits.
- Keep baseline, ablation and final evaluation scripts identical except for the intended variable.
- Report task success, episode count, failures, and confidence intervals or seed variability. Do not compare different suites/splits as if directly comparable.

## Results

| Experiment | Suite/split | Seeds | Success rate | Notes |
|---|---|---:|---:|---|
| Smoke test | synthetic tensors | 1 | N/A | Confirms code path only |
| Frozen backbone + action head | TODO | TODO | TODO | TODO |
| LoRA + action head | TODO | TODO | TODO | TODO |
| Action-conditioned world model | TODO | TODO | TODO | TODO |

## Ablations to run

1. Frozen backbone vs. LoRA fine-tuning.
2. Single-step action vs. chunked action prediction (e.g. horizons 1, 4, 8).
3. World-model loss weight (0, low, medium) and action-selection scoring.
4. Data mixture / weighting, with a fixed evaluation split.
5. Embodiment conditioning vs. separate per-embodiment heads, once two validated action configurations exist.

## Limitations and safety

This is an academic simulation project. It is not validated for deployment on physical robots. Learned action predictions may be unsafe or fail under distribution shift; real-world use requires hardware-specific calibration, safety constraints, supervised testing, and expert oversight. Performance depends on dataset quality, simulator fidelity, and task split.

## Citation and acknowledgements

TODO: list all papers, pretrained models, benchmark/data sources, software dependencies, licenses, and any borrowed code. Follow each source's citation and use terms.

## Author

TODO: your name, institution, contact, and project status.
