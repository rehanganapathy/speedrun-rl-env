# HMNE Runbook

Operational reference: every command needed to take this repo from a fresh clone to a trained adapter and a deployed demo, with the gotchas we actually hit in production runs.

For the conceptual pitch and architecture see [`README.md`](README.md). For the full mechanic spec see [`DESIGN.md`](DESIGN.md).

---

## Table of contents

1. [Prerequisites](#1-prerequisites)
2. [Local setup](#2-local-setup)
3. [Local play & serve](#3-local-play--serve)
4. [SFT data prep](#4-sft-data-prep)
5. [Full HF training pipeline (SFT → GRPO → Eval)](#5-full-hf-training-pipeline-sft--grpo--eval)
6. [Smoke pipeline (validate before committing 4+ hours)](#6-smoke-pipeline-validate-before-committing-4-hours)
7. [Monitoring & artifact retrieval](#7-monitoring--artifact-retrieval)
8. [Deploying the playable demo to a HF Space](#8-deploying-the-playable-demo-to-a-hf-space)
9. [Reference: env vars, GPU sizes, expected wall clock](#9-reference-env-vars-gpu-sizes-expected-wall-clock)
10. [Gotchas (with verified fixes)](#10-gotchas-with-verified-fixes)

---

## 1. Prerequisites

| Need | Why | Where |
|---|---|---|
| Python 3.10+ on your laptop | env runs locally; HF Jobs has its own Python | system / pyenv |
| `HF_TOKEN` with **Write** scope | Needed to submit Jobs and push adapters/datasets | https://huggingface.co/settings/tokens |
| Hugging Face Pro / Enterprise (for HF Jobs) | Free accounts can't submit Jobs | https://huggingface.co/pricing |
| `git`, `make` | the Makefile drives every workflow | system |
| ~5 GB disk | `.venv` + adapter caches | local |

GPUs are accessed remotely via HF Jobs. **No local GPU is required.** Training picks `a10g-large` (24 GB VRAM) by default; the larger `a100-large` is faster but harder to schedule.

Once you have a token:

```bash
export HF_TOKEN=hf_xxxxxxxxxxxxxxxxx
```

---

## 2. Local setup

```bash
git clone <this-repo> meta-hf-hackathon
cd meta-hf-hackathon
make install          # creates .venv, installs editable hmne + matplotlib
make test             # 38 unit tests, ~0.05s — run this any time you edit env/reward code
```

Everything below assumes `.venv/bin/python` exists. The Makefile points at it explicitly so you do **not** need to `source .venv/bin/activate`.

---

## 3. Local play & serve

The OpenEnv server is a vanilla FastAPI app. It serves the env, the OpenAPI docs, and a single-page playable demo at `/`.

```bash
make serve            # http://localhost:8000  → playable HTML demo
                      # http://localhost:8000/docs → Swagger UI
                      # http://localhost:8000/openapi.json → spec
```

Drive it from Python:

```python
from hmne.client import HMHTTPClient
client = HMHTTPClient("http://localhost:8000")
obs = client.reset(seed=42)
print(obs.rendered_prompt)
obs = client.step('<action>{"location":"office","strategy":"cooperate","offer":2,"signal":"trade"}</action>')
print(obs.reward, obs.reward_components)
```

Or run the heuristic baseline in-process (no server):

```bash
.venv/bin/python -c "
from hmne.server.environment import HMEnvironment
from hmne.server.heuristic_agent import HeuristicAgent
from hmne.models import HMAction
env, agent = HMEnvironment(seed=42), HeuristicAgent()
obs = env.reset()
while not obs.done:
    obs = env.step(HMAction(text=agent.choose(obs)))
print('total reward', obs.cumulative_reward)
"
```

Generate the curated scenario report and the heuristic-only eval table:

```bash
make scenarios        # outputs/scenario_report.{json,md}
make eval             # outputs/plots/grpo_eval_summary.{json,md,png}
```

---

## 4. SFT data prep

The SFT teacher is **rollout-search**: for every prompt, it enumerates `(location, strategy, offer)`, simulates 3 steps forward through a copy of the env, picks the highest-discounted-utility action, then derives a consistent `signal` label. This dataset is what you upload to the Hub and reference in the SFT job.

```bash
# 1. Generate ~300 examples across all 4 curriculum pools
make sft-data         # writes hmne/data/sft_warmup.jsonl (~10-20 sec)

# 2. Reshape into HF Datasets layout (train/validation JSONL)
make sft-export       # writes hf_autotrain_data/{train,validation}.jsonl

# 3. Push to the Hub (this is what the SFT job will pull)
.venv/bin/huggingface-cli upload \
  YOUR_USERNAME/hmne-sft-v2 hf_autotrain_data --repo-type dataset
```

Once you've done this once, you don't need to do it again unless you change reward shaping, opponent behaviour, the action grammar, or the curriculum stages. Whenever you do, bump the dataset version (`hmne-sft-v2` → `v3`) so old SFT runs stay reproducible.

---

## 5. Full HF training pipeline (SFT → GRPO → Eval)

End-to-end this takes roughly **4-5 hours wall clock** with the validated `a10g-large` config. Every step uploads its outputs to the Hub so the next step can warm-start from them.

> **Important:** `a100-large` is the Makefile default but in practice gets stuck in `SCHEDULING` for an unbounded amount of time. We override to `a10g-large` for every training run below — it's smaller (24 GB vs 80 GB) but consistently schedulable.

### 5a. Full SFT (~18 min train + ~3 min upload)

```bash
export HF_TOKEN=hf_...

.venv/bin/python hmne/scripts/launch_hf_sft_job.py \
  --dataset-repo  YOUR_USERNAME/hmne-sft-v2 \
  --output-repo   YOUR_USERNAME/hmne-qwen3-8b-sft \
  --model-name-or-path Qwen/Qwen3-8B \
  --flavor        a10g-large \
  --epochs        3 \
  --per-device-train-batch-size 4 \
  --gradient-accumulation-steps 4 \
  --logging-steps 1
```

Effective batch: `4 × 4 = 16`. Expected curve: eval_loss ≈ 0.57 (epoch 1) → 0.16 (epoch 2) → **0.14 (epoch 3)** with token accuracy ≈ 95%. Adapter pushed to `YOUR_USERNAME/hmne-qwen3-8b-sft`.

### 5b. Full GRPO (~3.5 hr train + ~3 min upload)

```bash
.venv/bin/python hmne/scripts/launch_hf_grpo_job.py \
  --model-name-or-path  YOUR_USERNAME/hmne-qwen3-8b-sft \
  --output-repo         YOUR_USERNAME/hmne-qwen3-8b-grpo \
  --flavor              a10g-large \
  --stage-pools         easy,mixed,hard,deceptive \
  --stage-steps         25,30,30,20 \
  --num-prompts-per-stage 128 \
  --num-generations     8 \
  --per-device-train-batch-size 1 \
  --gradient-accumulation-steps 4 \
  --save-steps          25 \
  --logging-steps       1
```

Why this exact memory profile? `a10g-large` has 24 GB VRAM. With Qwen3-8B in 4-bit + LoRA + 8 generations × 1 prompt per micro-batch, peak memory lands around 20-22 GB. Bumping `--per-device-train-batch-size` to 2 or `--num-generations` to 16 reliably OOMs.

Expected curve (mean reward per stage, you'll see it in `rewards/reward_func/mean`):
- easy → ~0.27
- mixed → ~0.55  (**~2× jump** as the policy starts modeling TitForTat)
- hard → ~0.65
- deceptive → ~0.46  (drop on the Chameleon stage is normal — it's intentionally adversarial)

Adapter pushed to `YOUR_USERNAME/hmne-qwen3-8b-grpo`.

### 5c. Full eval (~22 min)

```bash
.venv/bin/python hmne/scripts/launch_hf_eval_job.py \
  --adapter-path  YOUR_USERNAME/hmne-qwen3-8b-grpo \
  --output-repo   YOUR_USERNAME/hmne-qwen3-8b-eval \
  --pools         easy,mixed,hard,deceptive \
  --seeds         3407,3408,3409 \
  --max-timesteps 20 \
  --flavor        a10g-large
```

12 episodes total (4 pools × 3 seeds × 1 episode each). Adapter is benchmarked head-to-head against the heuristic baseline on every pool. Outputs (markdown table + JSON + matplotlib PNG) land at `YOUR_USERNAME/hmne-qwen3-8b-eval/eval/`.

### 5d. Pull eval results back locally

```bash
mkdir -p eval_results/full
HF_TOKEN=$HF_TOKEN HF_HOME=$(pwd)/.hfcache .venv/bin/python -c "
from huggingface_hub import hf_hub_download
import shutil, os
for fn in ['eval/grpo_eval_summary.md','eval/grpo_eval_summary.json','eval/grpo_eval_summary.png']:
    p = hf_hub_download('YOUR_USERNAME/hmne-qwen3-8b-eval', fn, token=os.environ['HF_TOKEN'])
    shutil.copy(p, f'eval_results/full/{fn.split(chr(47))[-1]}')
    print('downloaded', fn)
"
```

The `HF_HOME=$(pwd)/.hfcache` override is **required** if your global `~/.cache/huggingface` is sandboxed or read-only. Skip it otherwise.

---

## 6. Smoke pipeline (validate before committing 4+ hours)

Whenever you change the env, the action grammar, the reward function, or the script bash commands, run the smoke pipeline first. It exercises the entire submit→train→upload loop on tiny inputs in roughly **30 minutes total**.

```bash
# Smoke SFT — 1 epoch on the same dataset (~7 min)
DATASET_REPO=YOUR_USERNAME/hmne-sft-v2 \
OUTPUT_REPO=YOUR_USERNAME/hmne-qwen3-8b-sft-smoke \
GPU_FLAVOR=a10g-large make smoke-sft-job

# Smoke GRPO — 2 stages × 5 steps × 32 prompts (~17 min)
SFT_REPO=YOUR_USERNAME/hmne-qwen3-8b-sft-smoke \
OUTPUT_REPO=YOUR_USERNAME/hmne-qwen3-8b-grpo-smoke \
GPU_FLAVOR=a10g-large make smoke-grpo-job

# Smoke eval — 2 pools × 1 seed (~6 min) — run via the launcher directly
.venv/bin/python hmne/scripts/launch_hf_eval_job.py \
  --adapter-path YOUR_USERNAME/hmne-qwen3-8b-grpo-smoke \
  --output-repo  YOUR_USERNAME/hmne-qwen3-8b-eval-smoke \
  --pools easy,deceptive --seeds 3407 \
  --flavor a10g-large
```

If all three smoke jobs reach `COMPLETED`, the full runs in §5 will too. If a smoke job dies on dependencies, fix it there, not in a 4-hour run.

---

## 7. Monitoring & artifact retrieval

`launch_hf_*_job.py` returns a job ID and exits. To watch live:

```python
# .venv/bin/python ...
import os, time
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
JOB_ID, USER = "<job-id-from-submit>", "YOUR_USERNAME"

last = 0
while True:
    job = api.inspect_job(job_id=JOB_ID, namespace=USER)
    print("STAGE:", job.status.stage)
    logs = list(api.fetch_job_logs(job_id=JOB_ID, namespace=USER))
    for entry in logs[last:]:
        line = entry.data if hasattr(entry, "data") else str(entry)
        print("  ", line.rstrip())
    last = len(logs)
    if job.status.stage in ("COMPLETED", "ERROR", "CANCELED", "DELETED"):
        break
    time.sleep(60)
```

Cancel a stuck job:

```python
api.cancel_job(job_id=JOB_ID, namespace=USER)
```

List recent jobs:

```python
for j in api.list_jobs(namespace=USER):
    print(j.id, j.status.stage, j.created_at)
```

After the run finishes, all artifacts are on the Hub. To pull them back, see §5d (eval) or just `git clone https://huggingface.co/YOUR_USERNAME/hmne-qwen3-8b-grpo` for the adapter weights.

---

## 8. Deploying the playable demo to a HF Space

```bash
USERNAME=YOUR_USERNAME make deploy
# → pushes hmne/server/ + static/play.html to https://huggingface.co/spaces/YOUR_USERNAME/hmne
```

The Space mounts the FastAPI app at `/` (playable demo) and `/docs` (Swagger). The env runs entirely server-side; no GPU is needed for the Space.

---

## 9. Reference: env vars, GPU sizes, expected wall clock

### Environment variables

| Var | Required for | Notes |
|---|---|---|
| `HF_TOKEN` | every HF Jobs / Hub interaction | needs **Write** scope |
| `HF_HOME` | downloading artifacts when global cache is sandboxed | set to `$(pwd)/.hfcache` |
| `DATASET_REPO` | `make sft-job` | e.g. `YOU/hmne-sft-v2` |
| `SFT_REPO` | `make grpo-job` | e.g. `YOU/hmne-qwen3-8b-sft` |
| `OUTPUT_REPO` | every `*-job` target | output adapter / eval bundle repo |
| `ADAPTER_PATH` | `make eval-adapter`, `make eval-job` | defaults to `Rehangmu1710/hmne-qwen3-8b-grpo` |
| `BASE_MODEL` | `make sft-job` | defaults to `Qwen/Qwen3-8B` |
| `GPU_FLAVOR` | training jobs | **override to `a10g-large`** in practice |
| `EVAL_FLAVOR` | `make eval-job` | defaults to `a10g-large` |

### GPU flavors we've validated

| Flavor | VRAM | Schedules promptly? | Use for |
|---|---|---|---|
| `l4x1` | 24 GB | flaky — frequently stuck `SCHEDULING` | (avoid) |
| `a10g-large` | 24 GB | **yes — our default** | SFT, GRPO, Eval |
| `a100-large` | 80 GB | sometimes — depends on org quota | only when a10g OOMs |

### Wall-clock budget (Qwen3-8B, `a10g-large`)

| Step | Compute | Wall clock |
|---|---|---|
| SFT (3 epochs, 270 examples, bs=4 ga=4) | ~51 update steps | **~18 min train + 3 min upload** |
| GRPO (4 stages × {25,30,30,20} = 105 steps, bs=1 ga=4 num_gens=8) | ~125 s / step | **~3.5 hr train + 3 min upload** |
| Eval (4 pools × 3 seeds × 20 timesteps) | 240 model calls | **~22 min** |
| **End-to-end** | — | **~4.5 hr** |

The SFT smoke run is ~7 min; the GRPO smoke run is ~17 min; the eval smoke run is ~6 min. Roughly 30 min total to validate the loop.

---

## 10. Gotchas (with verified fixes)

These are real failures we hit — they're documented here so you don't have to re-discover them.

### G1. `whoami` rate-limited on rapid resubmits

**Symptom:** preflight in `launch_hf_*_job.py` dies with `You've hit the rate limit for the /whoami-v2 endpoint`.

**Fix (already merged):** the preflight in all three launchers swallows rate-limit errors and prints a warning instead of exiting:

```python
try:
    info = api.whoami()
except Exception as exc:
    if "rate limit" in str(exc).lower() or "429" in str(exc):
        print(f"  ! /api/whoami rate-limited; skipping preflight namespace check.")
        return
    raise
```

If you hit it anyway (e.g. resubmitting more than once a minute) just wait 30 seconds and retry.

### G2. GRPO/Eval jobs OOM with `libnvJitLink.so.13` missing

**Symptom:** `RuntimeError: 🚨 CUDA SETUP ERROR: Missing dependency: libnvJitLink.so.13 🚨` somewhere in the bnb call stack.

**Root cause:** `pip install unsloth` upgrades `torch` to the latest PyPI wheel, which on recent versions defaults to a **CUDA 13** build. `bitsandbytes` 0.46+ then looks for CUDA-13 runtime libs (`libnvJitLink.so.13`) which don't exist in the `pytorch:2.6.0-cuda12.4` base image.

**Fix (already merged):** `launch_hf_grpo_job.py` and `launch_hf_eval_job.py` both pin the entire torch family to the CUDA 12.8 wheel index *before* installing unsloth/bnb:

```bash
pip install --upgrade --force-reinstall \
  torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128 && \
pip install --upgrade-strategy only-if-needed bitsandbytes && \
pip install --upgrade-strategy only-if-needed accelerate datasets huggingface_hub matplotlib peft transformers trl unsloth
```

Don't reorder — install torch first, bnb second, unsloth last.

### G3. Job stuck in `SCHEDULING` indefinitely

**Symptom:** `inspect_job` shows `JobStatus(stage='SCHEDULING', ...)` for 10+ minutes with no progress.

**Cause:** the requested GPU flavor has no available capacity in your region/org.

**Fix:** cancel and resubmit on a smaller flavor. We've seen `l4x1` and `a100-large` both hang for tens of minutes; `a10g-large` schedules within ~30 seconds reliably.

```python
api.cancel_job(job_id=STUCK_JOB_ID, namespace=USER)
```

Then re-run with `--flavor a10g-large`.

### G4. Sandboxed `~/.cache/huggingface` permission denied when downloading artifacts

**Symptom:** `PermissionError: [Errno 1] Operation not permitted: '/Users/.../.cache/huggingface/hub'` when calling `hf_hub_download` from a constrained shell.

**Fix:** redirect HF cache to a workspace-local directory:

```bash
HF_HOME=$(pwd)/.hfcache .venv/bin/python <your-script>
```

### G5. Connection / DNS errors from the local monitor

**Symptom:** `httpx.ConnectError: [Errno 8] nodename nor servname provided`.

**Cause:** transient DNS hiccup on your local machine. **The remote job is not affected.**

**Fix:** the monitor snippet in §7 already retries up to 8 consecutive failures. If it gives up anyway, just re-run it — `inspect_job` and `fetch_job_logs` are idempotent and will resume from wherever the remote job actually is.

### G6. SFT epoch=3 reports `train_loss: 0.68` but eval_loss is 0.14

**Not a bug.** `train_loss` is the windowed average over all training batches across all epochs (so it's pulled up by the high losses from epoch 1). The per-step `loss` line right before the final `train_runtime` line shows the actual final-step value (~0.13). Trust `eval_loss` and the per-step `loss` curve, not the aggregate `train_loss`.

### G7. GRPO `train_runtime` reports a much smaller number than wall clock

**Not a bug.** TRL's `train_runtime` resets per stage (each curriculum stage instantiates a new `Trainer`). The reported value is for the *last* stage only. To get total wall clock, sum the per-stage `train_runtime`s, or just look at `created_at` → `ended_at` from `inspect_job`.

---

## Quick reference card

```bash
# one-time
make install && make test
export HF_TOKEN=hf_...

# data
make sft-data && make sft-export
huggingface-cli upload YOU/hmne-sft-v2 hf_autotrain_data --repo-type dataset

# smoke (~30 min, do this whenever you touch env or training code)
DATASET_REPO=YOU/hmne-sft-v2 OUTPUT_REPO=YOU/hmne-qwen3-8b-sft-smoke \
  GPU_FLAVOR=a10g-large make smoke-sft-job
SFT_REPO=YOU/hmne-qwen3-8b-sft-smoke OUTPUT_REPO=YOU/hmne-qwen3-8b-grpo-smoke \
  GPU_FLAVOR=a10g-large make smoke-grpo-job

# full pipeline (~4.5 hr)
.venv/bin/python hmne/scripts/launch_hf_sft_job.py \
  --dataset-repo YOU/hmne-sft-v2 --output-repo YOU/hmne-qwen3-8b-sft \
  --model-name-or-path Qwen/Qwen3-8B --flavor a10g-large \
  --epochs 3 --per-device-train-batch-size 4 --gradient-accumulation-steps 4 --logging-steps 1

.venv/bin/python hmne/scripts/launch_hf_grpo_job.py \
  --model-name-or-path YOU/hmne-qwen3-8b-sft --output-repo YOU/hmne-qwen3-8b-grpo \
  --flavor a10g-large \
  --stage-pools easy,mixed,hard,deceptive --stage-steps 25,30,30,20 \
  --num-prompts-per-stage 128 --num-generations 8 \
  --per-device-train-batch-size 1 --gradient-accumulation-steps 4 \
  --save-steps 25 --logging-steps 1

.venv/bin/python hmne/scripts/launch_hf_eval_job.py \
  --adapter-path YOU/hmne-qwen3-8b-grpo --output-repo YOU/hmne-qwen3-8b-eval \
  --pools easy,mixed,hard,deceptive --seeds 3407,3408,3409 \
  --max-timesteps 20 --flavor a10g-large

# demo
USERNAME=YOU make deploy
```
