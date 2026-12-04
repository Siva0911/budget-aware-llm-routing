# Budget-aware LLM routing

When should a small language model hand a question to a large one? This repository studies that question when the number of large-model calls is capped, and the cap changes over time.

A small model (Qwen3-1.7B) answers every GSM8K math question. A router decides, question by question, whether to keep that answer or send the question to a large model (Qwen3-8B). In every block of 100 questions, at most 10%, 30% or 50% can go to the large model, and the cap changes from block to block.

The study compares:

- **Signals** that tell when the small model is wrong: token probabilities, entropy, margins, P(True), embeddings, sampling consistency (does the model give the same answer when asked again?) and a temperature-perturbation signal.
- **Routers**: a tuned confidence threshold, the same threshold with budget pacing, LinUCB (a contextual bandit), trained scorers (logistic, gradient-boosted trees, MLP), and a two-stage router that samples only the questions it is unsure about.
- **Published routing rules**, each re-run on the same two models: Jitkrittum et al. 2023, Gupta et al. 2024, Ramirez et al. 2024 and Yue et al. 2024.

Every setting was chosen on 500 validation questions, and the 1,319 GSM8K test questions were used once with the design frozen.

## Results on the test set

The small model alone answers 82.5% correctly and the large model alone 94.1%.

| Router | Accuracy | Compute (TFLOPs per question) |
|---|---|---|
| Oracle (upper bound) | 94.7% | 2.2 |
| Large model on every question | 94.1% | 6.30 |
| Threshold + pacing, with consistency and temperature signals | 91.6% | 10.2 |
| Threshold with consistency (keeps the majority answer) | 91.3% | 10.1 |
| Yue et al. 2024 (5 samples) | 91.2% | 9.71 |
| Two-stage router (2 samples on the 75% least confident questions) | 89.7% | 5.53 |
| Threshold, original four signals (no samples) | 88.6% | 3.55 |
| Gupta et al. 2024 | 88.5% | 3.55 |
| Ramirez et al. 2024 (mean margin) | 88.1% | 3.34 |
| Jitkrittum et al. 2023 | 88.1% | 3.37 |
| Small model only | 82.5% | 1.35 |

- **Sampling consistency is the strongest signal** (AUROC 0.88 for spotting a wrong small-model answer). It halves the errors the router misses: at the 30% budget, about 50 of 231 errors are missed, against about 104 without it.
- **With consistency, the threshold router beats the Jitkrittum, Gupta and Ramirez rules by 2.8 to 5.5 points** (95% confidence intervals above zero) and ties with Yue et al.
- **Cheaper sampling works only in part.** The two-stage router beats Yue's rule at 2 samples (+1.2 points) and ties it at 3 samples with 18% less compute, but falls 1.5 points short of the 5-sample rule.
- **What adds little:** LinUCB does not beat the tuned threshold, gradient-boosted trees do worse than logistic regression, and the temperature signal (AUROC 0.75) barely changes routing accuracy.

Compute counts every model call, prompt included, as 2 x parameters x tokens. Every comparison is a paired bootstrap test with a 95% confidence interval, over 5 budget schedules and 20 question orders. All numbers are in `results/`.

## Reproducing the results

### Rerun the analysis from the saved answers (no GPU)

The saved model answers and samples are attached to the v1.0 release as `model_answers.zip` (about 36 MB). Unzip it in the repository folder, so that `data/cache/` and `data_latency/cache/` appear, then:

```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```

```bash
python run_all.py --no-gpu
```

That reruns the validation studies in about 15 minutes. `results/` already holds the one test run; the code refuses a second one while `results/cost/test/` exists.

### Run everything from scratch (NVIDIA GPU)

On a 24 GB GPU (Quadro RTX 6000) this took about a day.

**1. Set up Python:**

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install --upgrade pip && pip install -r requirements.txt
```

**2. Download both models (about 20 GB):**

```bash
python -c "from huggingface_hub import snapshot_download as d; d('Qwen/Qwen3-1.7B'); d('Qwen/Qwen3-8B')"
```

**3. Check every GPU step on 8 questions (about 10 minutes):**

```bash
python run_all.py --check --batch 8
```

**4. Run everything, then the validation studies.** Use tmux so it survives a logout. If it stops, run the same command again; finished questions are skipped.

```bash
python run_all.py --batch 8
```

`--batch 8` fits a 24 GB GPU. On 40 GB or more, leave it out (default 16). If you see "CUDA out of memory", use `--batch 4`.

**5. Run the test split once,** with no GPU:

```bash
python run_all.py --stage test --no-gpu
```

## What it produces

For each stage (`val` and `test`):

- `results/cost/<stage>/`: the main results.
  - `summary.csv`: accuracy, reward, escalation, samples per question and compute for every router.
  - `hypotheses.csv`: for the frozen two-stage router: H4 against Yue's rule at 5 samples, the 2-point bar against the plain threshold router, the comparison with the large model on every question, and (once the temperature signal is computed) whether adding it to the first stage helps.
  - `sample_counts.csv`: how good the signals are at each number of samples, and how accurate the majority answer is on its own.
  - `paired_tests.csv`: every router against the free router, against Yue's rule at each number of samples, and against the large model on every question.
  - `accuracy_vs_compute.png`: accuracy against compute.
- `results/signals/<stage>/`: the signal ranking (`signal_ranking.csv` has the AUROC of every signal, including the temperature signal), every router against the four-signal router, and H1 and H3 (`hypotheses.csv`).
- `results/routing/<stage>/`: every router, H2, each ablation, and the four paper rules (`paper[...]` rows). `gbt[...]` rows use gradient-boosted trees instead of the logistic model. Routers that read samples keep the majority answer of the samples.
- `results/errors/<stage>_accuracy/` and `<stage>_reward/`: the missed-error analysis, with `missed_<signal set>.csv` for reading each set's errors by hand.
- `logs/`: the printed output, the settings and the package versions.

Validation numbers are optimistic, because the cut-offs and the frozen setting were picked there. Report the test numbers.

## The hypotheses

| | Question | Supported when | Where |
|---|---|---|---|
| H1 | Does the best free signal combination beat the best earlier signal set? | CI lower end above 0 | `results/signals/<stage>/hypotheses.csv` |
| H2 | Does LinUCB with pacing beat the threshold router by 2 points? | CI lower end at 2 or above | printed in the routing study |
| H3 | Does a learned scorer on all signals beat the best free combination? | CI lower end above 0 | `results/signals/<stage>/hypotheses.csv` |
| H4 | Does sampling only the unsure questions match sampling every question, for less compute? | CI contains 0 and compute is lower | `results/cost/<stage>/hypotheses.csv` |
| Bar | Does the frozen router beat the plain threshold router by 2 points? | CI lower end at 2 or above | `results/cost/<stage>/hypotheses.csv` |
| Temperature | Does the temperature signal separate right from wrong answers, and does it improve routing? | AUROC above 0.5; paired tests with CI above 0 | `signal_ranking.csv`, `results/routing/<stage>/`, `results/cost/<stage>/hypotheses.csv` |
| Large | Does the frozen router match the large model on every question, for less compute? | CI contains 0 (or is above it) and compute is lower | `results/cost/<stage>/hypotheses.csv` |

## How the code flows

`run_all.py` runs these steps:

1. For each split, both models answer every question (`scripts/generate.py`). The small model then gives P(True) and embeddings (`scripts/extra_signals.py`), 5 sampled answers (`scripts/consistency.py`) and the temperature signal (`scripts/temperature_signals.py`). Everything is saved in `data/cache/`.
2. Both models answer 200 test questions one at a time, only to measure latency.
3. It checks each split's saved answers (`scripts/inspect_cache.py`). The test split is checked only in the test run.
4. The missed-error analysis (`scripts/run_error_analysis.py`), then the signal, routing and cost studies (`scripts/run_signal_study.py`, `run_routing_study.py`, `run_cost_study.py`).
5. It saves the settings and package versions in `logs/`.

Inside the studies, `router/features.py` joins the saved answers into one table per split. Each router gives every question a score, and a higher score means it's more worth sending to the large model. `router/simulate.py` tunes the cut-offs on validation and replays the questions under the block budgets. `router/evaluate.py` adds up accuracy, reward, compute and latency over 5 budget schedules and 20 question orders, and compares routers with paired bootstrap tests.

The frozen design is in `router/config.py`: `FINAL_K = 2` samples on the `FINAL_SHARE = 0.75` least confident questions.

The temperature signal (`router/temperature.py`): the small model reads its own saved answer once more, and at every answer token its word probabilities at temperature 1.0 are compared with those at 0.7. The signals are the mean and largest KL divergence between the two, and the mean change in the answer tokens' log-probability. Nothing is generated, so the answers don't change. It counts as free in compute, because a deployed router can take the same numbers from the logits while the answer is written.

## Options

Leave these alone to reproduce the reported results.

- `--batch 16`: questions per batch for the GPU steps.
- `--samples 5`: sampled answers per question.
- `--no-gpu`: skip the GPU steps and rerun the studies from the saved answers.
- `ROUTER_TUNE_OBJECTIVE=reward`: tune cut-offs for the reward instead of accuracy.
- `ROUTER_W_COMPUTE=0.1`, `ROUTER_W_BUDGET=0.1`: reward weights (see `router/reward.py`).
- `ROUTER_FIXED_CONFIDENCE=0.85`: the fixed threshold.
- `ROUTER_H2_MARGIN=0.02`: the bar for beating the threshold router (2 percentage points, as in the proposal).

## Code layout

```
run_all.py   runs everything
router/      config.py (every setting), data.py, generate.py, signals.py, consistency.py,
             temperature.py, features.py, budget.py, reward.py, policies.py, paper_baselines.py, scorers.py,
             simulate.py, evaluate.py
scripts/     generate.py, extra_signals.py, consistency.py, temperature_signals.py, inspect_cache.py, make_splits.py,
             run_error_analysis.py, run_signal_study.py, run_routing_study.py, run_cost_study.py
tests/       20 unit tests
data/splits/ the fixed train, validation and test questions (seed 42)
```
