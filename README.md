# LLM Inference Energy & Latency Predictor

Predicts the energy and latency of transformer inference from cheap static
features, then picks the batch size that minimizes energy per token under a
latency cap. Measured on two GPUs: an RTX 5070 Ti laptop (12 GB, Blackwell)
and a Colab Tesla T4 (16 GB).

## What it does

- **Measures** energy per token, time-to-first-token (TTFT), and time-per-
  output-token (TPOT) for real decoding runs, using NVML's energy counter.
- **Predicts** those three targets, plus peak memory, from features available
  before a run (parameters, layers, KV-heads, batch size, prompt length).
- **Selects** the energy-optimal batch size that stays under a TPOT cap and
  fits in memory.

## Data

Five models — distilGPT-2, GPT-2, GPT-2 medium, Qwen2.5-0.5B, TinyLlama-1.1B
— swept over batch sizes 1–128 and prompt lengths 128/256/512, three repeats
each, with a fixed 128-token output (1 prefill + 127 decode steps).

- `data/sweep_v2_..._5070_ti...csv` — 360 configs (357 successful, 1 OOM, 2 skipped), laptop.
- `data/sweep_v2_tesla_t4.csv` — 360 runs, T4.

Repeats agree to ~4% median. Energy is read as the NVML counter difference
over a window of several seconds; idle power is logged and subtracted for an
"above idle" column. Runs measured plugged in, turbo mode.

## Key results (held-out model: GPT-2 medium)

- **Prediction.** A residual model — a physics baseline plus a gradient-
  boosting correction — predicts energy per token within ~21% on a model it
  never saw, nearly unbiased (mean predicted/actual 1.03). Every alternative
  fails to generalize, each in its own way: linear regression over-extrapolates
  (90%), plain gradient boosting clamps and under-predicts (44%, 0.56x), and
  the MLP is unstable (65–800% across seeds).
- **Selection.** On the held-out model the selector picks the exact-optimal
  batch in 78% of cases (79% across all five models), always within one step,
  with ~0% median energy regret — because energy is flat near the knee, so
  ranking survives the error. A latency safety margin eliminates all cap
  violations, at the cost of exact-match (67% held-out, 62% across all models)
  and within-one-step (92.9% across all models).
- **Peak memory.** A two-regime analytical model — weights + max(prefill
  activations, full KV cache) — predicts peak memory within 5.2% on the held-
  out model and flags the one real OOM with margin. It raises one false alarm
  (GPT-2 medium, batch 128, prompt 512, which ran at 10.0 GB). That false
  alarm costs one held-out selection: at the 100 ms cap the selector falls back
  from batch 128 to 64, with 1.8% energy regret.
- **Cross-GPU transfer.** A laptop-trained predictor transfers to the T4 at
  roughly baseline accuracy. Energy per token is nearly GPU-invariant. TTFT
  needs a per-GPU recalibration: refitting the TTFT baseline's two constants on
  the T4 cuts its transfer error from 40% to 19%.

## Repo layout

- `gate.py`, `check_oom.py` — hardware checks (energy counter works; OOM
  fallback disabled).
- `measure.py` — single-run prefill/decode timing and energy measurement.
- `sweep.py` — the full sweep (one model at a time, shuffled, OOM logged).
- `download_models.py` — caches the five models.
- `notebooks/` — T4 sweep (Colab), model comparison, selector, plots.
- `data/` — the two sweep CSVs.
- `figures/` — knee plot, predicted-vs-actual.

## Reproduce

```
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python gate.py            # confirm the energy counter works
python download_models.py
python sweep.py
```

Analysis notebooks run on any machine (CPU-only; no GPU needed).

## AI assistance

Code was written with Claude Code under my direction. I designed the
experiments and the measurement method, made the modeling decisions, and
checked all results against the raw data. Claude was also used to
stress-test the methodology and to help with the writing.