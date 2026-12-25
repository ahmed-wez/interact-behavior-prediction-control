# INTERACT

Research on predicting consequential model interactions and preventing unwanted behavior during useful continued learning.

**No generalizable predictor or capability-preserving prevention framework has yet been demonstrated.**

Read the [funding report](FUNDING_REPORT.md), [evidence and scope guide](docs/EVIDENCE_AND_SCOPE.md) and [reproduction instructions](docs/REPRODUCIBILITY.md).

## What the current evidence establishes

- A preselected derivative-based predictor matched 85/128 first tokens but only 5/128 complete answers in V105 cohort 1. Component copying reached 111/128. The larger frozen study remains unevaluable after a documented stopping deviation.
- A fixed model answered 64/64 synthetic game prompts correctly with facts first and 32/64 with the query first. Task-direction additions did not selectively repair the failure. Retrospective decoding recovered all input bits on one cross-scene split without supplying a neural repair.
- On eight conflict pairs, the failing layout reversed the relevant answer-margin ordering. This excludes shared order-preserving threshold corrections for those pairs, not general internal interventions.
- Ordinary, pairing and signed interaction learning all failed the original intended-rule witness under matched exposure.
- Curriculum and shuffled training ended with identical 128 named responses but 5 versus 35 retention regressions. These correspond to one versus seven configurations repeated across five layouts. Neither learned the intended rule.

The model is Qwen2.5-0.5B-Instruct at revision `7ae557604adf67be50417f59c2c2f167def9a775`. Treatments share a pretrained model and are often dependent. The counts are not independent model replications or population-level estimates.

## Reproduce the public analyses

Python 3.10 or newer is required. The release was checked with Python 3.13, NumPy 2.2.4 and Matplotlib 3.10.3.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis/reproduce_summary.py
python analysis/calculate_budget.py
python -m unittest discover -s tests -v
python analysis/plot_figures.py
```

These commands require no GPU, credentials, model download or paid service. They reproduce the released token comparisons, aggregate checks, budget and six figures. They do not rerun the original neural experiments.

## Repository contents

| Location | Contents |
|---|---|
| `analysis/` | Working CPU reproduction, budget and plotting programs |
| `results/` | Reviewed token-level exports, full intervention tables and aggregate data |
| `figures/` | Separate high-resolution PNG and vector SVG files |
| `experiments/historical/` | Available source versions for the completed report studies |
| `experiments/unrun_gate_candidate/` | Frozen but unsubmitted gate-projection candidate, with no neural outcome |
| `science/` | Mathematical and independent-audit code |
| `configs/` | Privacy-reviewed recorded protocols |
| `docs/source_provenance.json` | Original and released source hashes, including privacy substitutions |
| `tests/` | Independent checks of public result consistency and release contents |

Historical provider references and personal paths have been replaced by placeholders. Original integrity hashes remain historical evidence, so those privacy-edited snapshots are not turnkey provider submissions. Private trained checkpoints, native evidence archives, credentials and provider administration records are excluded. Exact neural reproduction therefore requires artifacts not distributed here. This limitation is described rather than hidden behind a green CPU test.

## Next scientific milestone

Establish genuinely acquired computations on fresh training streams and structures. Then freeze forecasts before unseen combinations and compare them against copying and direct evaluation at matched information budgets. A prevention trial requires both useful acquisition and real regressions under ordinary learning. The new gate-projection candidate is a hypothesis about a different learning route, not an established solution.

Track 1 is the mathematical prediction programme. Track 2 develops causal diagnosis and capability-preserving interventions. Track 3 remains paused as a separate experimental programme.

## Funding and license

The proposed incremental budget is $45. It is a paid backstop estimate for the next small-model phase, with free compute used first. No paid resource is started by this repository or by preparing the report. See [the calculation](results/budget_calculation.json).

Original INTERACT code and the released original synthetic data are provided under the [MIT license](LICENSE). Third-party dependencies and the upstream model retain their own licenses. No model weights are included. See [NOTICE](NOTICE).
