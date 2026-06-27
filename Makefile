PY ?= .venv/bin/python
PIP ?= .venv/bin/pip
SEED ?= 3407

# --- Defaults for HF Jobs / hub adapters ---
# Override on the command line, e.g.:
#   make sft-job DATASET_REPO=me/hmne-sft-v1 OUTPUT_REPO=me/hmne-qwen3-8b-sft
#   make grpo-job SFT_REPO=me/hmne-qwen3-8b-sft OUTPUT_REPO=me/hmne-qwen3-8b-grpo
BASE_MODEL    ?= Qwen/Qwen3-8B
GPU_FLAVOR    ?= a100-large
EVAL_FLAVOR   ?= a10g-large
ADAPTER_PATH  ?= Rehangmu1710/hmne-qwen3-8b-grpo

.PHONY: help install test serve sft-data sft-export eval eval-adapter scenarios scenarios-adapter sft-job grpo-job smoke-sft-job smoke-grpo-job eval-job deploy clean

help:
	@echo "HMNE Make targets:"
	@echo "  install            Create .venv and pip install -e hmne (CPU deps only)"
	@echo "  test               Run the unittest suite"
	@echo "  serve              Run the OpenEnv FastAPI server on localhost:8000"
	@echo "  sft-data           Generate the rollout-search SFT JSONL"
	@echo "  sft-export         Re-shape SFT JSONL into a HF Datasets layout"
	@echo "  eval               Heuristic baseline eval -> outputs/plots/grpo_eval_summary.{json,md,png}"
	@echo "  eval-adapter       Same as eval, plus loads ADAPTER_PATH (default: $(ADAPTER_PATH))"
	@echo "  scenarios          Replay scenario bank -> outputs/scenario_report.{json,md} (heuristic only)"
	@echo "  scenarios-adapter  Replay scenario bank with ADAPTER_PATH alongside the heuristic"
	@echo "  sft-job            Submit an HF Jobs SFT run for BASE_MODEL ($(BASE_MODEL)) on $(GPU_FLAVOR)"
	@echo "  grpo-job           Submit an HF Jobs GRPO run warm-started from SFT_REPO on $(GPU_FLAVOR)"
	@echo "  smoke-sft-job      Same as sft-job but 1 epoch on a tiny dataset (~3-5 min, validates submit/upload)"
	@echo "  smoke-grpo-job     Same as grpo-job but 5 steps/stage and 32 prompts/stage (~5 min, validates the loop)"
	@echo "  eval-job           Submit an HF Jobs eval run for ADAPTER_PATH on $(EVAL_FLAVOR)"
	@echo "  deploy             Stage + push the OpenEnv server to a Hugging Face Space (needs HF_TOKEN, USERNAME)"
	@echo "  clean              Remove __pycache__ and outputs/"

install:
	python3 -m venv .venv
	$(PIP) install --upgrade pip
	$(PIP) install -e hmne
	$(PIP) install matplotlib

test:
	$(PY) -m unittest discover tests

serve:
	$(PY) -m uvicorn hmne.server.app:app --reload --port 8000

sft-data:
	$(PY) hmne/scripts/generate_sft_data.py \
		--num-examples 300 \
		--profile-pools easy,mixed,hard,deceptive \
		--seed $(SEED)

sft-export:
	$(PY) hmne/scripts/export_hf_sft_data.py \
		--source-jsonl hmne/data/sft_warmup.jsonl \
		--out-dir hf_autotrain_data

eval:
	$(PY) hmne/scripts/evaluate_grpo.py \
		--pools easy,mixed,hard,deceptive \
		--seeds 3407,3408,3409 \
		--out-dir outputs/plots

eval-adapter:
	$(PY) hmne/scripts/evaluate_grpo.py \
		--pools easy,mixed,hard,deceptive \
		--seeds 3407,3408,3409 \
		--out-dir outputs/plots \
		--include-adapter --adapter-path $(ADAPTER_PATH)

scenarios:
	$(PY) hmne/scripts/run_scenarios.py --out-dir outputs

scenarios-adapter:
	$(PY) hmne/scripts/run_scenarios.py --out-dir outputs \
		--include-adapter --adapter-path $(ADAPTER_PATH)

sft-job:
	@if [ -z "$$HF_TOKEN" ]; then echo "set HF_TOKEN first"; exit 1; fi
	@if [ -z "$$DATASET_REPO" ]; then echo "DATASET_REPO=<user>/<dataset> required"; exit 1; fi
	@if [ -z "$$OUTPUT_REPO" ]; then echo "OUTPUT_REPO=<user>/hmne-qwen3-8b-sft required"; exit 1; fi
	$(PY) hmne/scripts/launch_hf_sft_job.py \
		--dataset-repo $$DATASET_REPO \
		--output-repo $$OUTPUT_REPO \
		--model-name-or-path $(BASE_MODEL) \
		--flavor $(GPU_FLAVOR)

grpo-job:
	@if [ -z "$$HF_TOKEN" ]; then echo "set HF_TOKEN first"; exit 1; fi
	@if [ -z "$$SFT_REPO" ]; then echo "SFT_REPO=<user>/hmne-qwen3-8b-sft required"; exit 1; fi
	@if [ -z "$$OUTPUT_REPO" ]; then echo "OUTPUT_REPO=<user>/hmne-qwen3-8b-grpo required"; exit 1; fi
	$(PY) hmne/scripts/launch_hf_grpo_job.py \
		--model-name-or-path $$SFT_REPO \
		--output-repo $$OUTPUT_REPO \
		--flavor $(GPU_FLAVOR)

smoke-sft-job:
	@if [ -z "$$HF_TOKEN" ]; then echo "set HF_TOKEN first"; exit 1; fi
	@if [ -z "$$DATASET_REPO" ]; then echo "DATASET_REPO=<user>/<dataset> required"; exit 1; fi
	@if [ -z "$$OUTPUT_REPO" ]; then echo "OUTPUT_REPO=<user>/hmne-qwen3-8b-sft-smoke required"; exit 1; fi
	$(PY) hmne/scripts/launch_hf_sft_job.py \
		--dataset-repo $$DATASET_REPO \
		--output-repo $$OUTPUT_REPO \
		--model-name-or-path $(BASE_MODEL) \
		--flavor $(GPU_FLAVOR) \
		--epochs 1 \
		--per-device-train-batch-size 4 \
		--gradient-accumulation-steps 2 \
		--logging-steps 1

smoke-grpo-job:
	@if [ -z "$$HF_TOKEN" ]; then echo "set HF_TOKEN first"; exit 1; fi
	@if [ -z "$$SFT_REPO" ]; then echo "SFT_REPO=<user>/hmne-qwen3-8b-sft-smoke required"; exit 1; fi
	@if [ -z "$$OUTPUT_REPO" ]; then echo "OUTPUT_REPO=<user>/hmne-qwen3-8b-grpo-smoke required"; exit 1; fi
	$(PY) hmne/scripts/launch_hf_grpo_job.py \
		--model-name-or-path $$SFT_REPO \
		--output-repo $$OUTPUT_REPO \
		--flavor $(GPU_FLAVOR) \
		--stage-pools easy,deceptive \
		--stage-steps 5,5 \
		--num-prompts-per-stage 32 \
		--save-steps 5

eval-job:
	@if [ -z "$$HF_TOKEN" ]; then echo "set HF_TOKEN first"; exit 1; fi
	@if [ -z "$$OUTPUT_REPO" ]; then echo "OUTPUT_REPO=<user>/hmne-qwen3-8b-grpo required"; exit 1; fi
	$(PY) hmne/scripts/launch_hf_eval_job.py \
		--adapter-path $(ADAPTER_PATH) \
		--output-repo $$OUTPUT_REPO \
		--flavor $(EVAL_FLAVOR)

deploy:
	@if [ -z "$$HF_TOKEN" ]; then echo "set HF_TOKEN first"; exit 1; fi
	@if [ -z "$$USERNAME" ]; then echo "USERNAME=<your-hf-user> required"; exit 1; fi
	$(PY) hmne/space/deploy.py --username $$USERNAME --space-name hmne --public

clean:
	rm -rf outputs/__pycache__ outputs/plots-current-env-check
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
