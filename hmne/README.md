# HMNE

Hidden-Motives Negotiation Environment (OpenEnv-style service).

## Quickstart

```bash
cd hmne
python -m venv .venv && source .venv/bin/activate
pip install -e .
uvicorn hmne.server.app:app --reload --port 8000
```

Then call `/reset`, `/step`, and `/state`.

## Notes

- Core environment logic: `hmne/server/environment.py`
- Reward decomposition: `hmne/server/rewards.py`
- Prompt rendering: `hmne/server/prompt_template.py`

## HF Jobs SFT

For a Hugging Face-native SFT run without AutoTrain:

1. Export your dataset into `train.jsonl` and `validation.jsonl` with a `text` column.
2. Upload that folder to a Hugging Face dataset repo.
3. Launch a cloud training job:

```bash
export HF_TOKEN=hf_your_token
python hmne/scripts/launch_hf_sft_job.py \
  --dataset-repo YOUR_USERNAME/hmne-sft-v1 \
  --output-repo YOUR_USERNAME/hmne-qwen25-3b-sft
```

The launcher submits the self-contained UV script at `hmne/scripts/hf_job_train_sft.py` to Hugging Face Jobs.

## HF Jobs GRPO

All model training should run on Hugging Face Jobs. After the SFT job uploads a warm-start adapter, use that Hub repo as the GRPO model path.

HF smoke run:

```bash
python hmne/scripts/launch_hf_grpo_job.py \
  --model-name-or-path YOUR_USERNAME/hmne-qwen25-3b-sft \
  --output-repo YOUR_USERNAME/hmne-qwen25-3b-grpo-smoke \
  --stage-pools easy \
  --stage-steps 5 \
  --num-prompts-per-stage 64 \
  --no-load-in-4bit
```

HF full staged run:

```bash
python hmne/scripts/launch_hf_grpo_job.py \
  --model-name-or-path YOUR_USERNAME/hmne-qwen25-3b-sft \
  --output-repo YOUR_USERNAME/hmne-qwen25-3b-grpo \
  --stage-pools easy,mixed,hard \
  --stage-steps 60,80,60 \
  --num-prompts-per-stage 512 \
  --no-load-in-4bit
```

The GRPO reward function replays each prompt from `(profile_pool, episode_seed, prefix_actions)` and fails hard if the rendered prompt does not match. The HF job uploads the final adapter plus `training_metrics.json` and `training_curves.svg` to the requested `--output-repo`.

Evaluate fixed seeds and write demo artifacts:

```bash
python hmne/scripts/evaluate_grpo.py \
  --adapter-path YOUR_USERNAME/hmne-qwen25-3b-grpo \
  --include-adapter
```

Or run the same evaluation on Hugging Face Jobs and upload artifacts under `eval/`:

```bash
python hmne/scripts/launch_hf_eval_job.py \
  --adapter-path YOUR_USERNAME/hmne-qwen25-3b-grpo \
  --output-repo YOUR_USERNAME/hmne-qwen25-3b-grpo \
  --no-load-in-4bit \
  --flavor a10g-large
```

Omit `--include-adapter` to evaluate only the heuristic baseline.
