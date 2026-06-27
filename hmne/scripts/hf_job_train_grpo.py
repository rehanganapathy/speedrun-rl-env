# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "accelerate",
#   "bitsandbytes",
#   "datasets",
#   "huggingface_hub",
#   "peft",
#   "torch",
#   "transformers",
#   "trl",
#   "unsloth",
# ]
# ///
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import runpy
import sys
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run HMNE GRPO on Hugging Face Jobs.")
    parser.add_argument("--source-dir", type=Path, default=Path("/tmp/hmne_src"))
    parser.add_argument("--output-repo", type=str, required=True, help="HF model repo to upload the final adapter to.")
    parser.add_argument("--model-name-or-path", type=str, default="outputs/hmne-sft")
    parser.add_argument("--output-dir", type=Path, default=Path("/data/outputs/hmne-grpo"))
    parser.add_argument("--stage-pools", type=str, default="easy,mixed,hard,deceptive")
    parser.add_argument("--stage-steps", type=str, default="50,60,60,40")
    parser.add_argument("--num-prompts-per-stage", type=int, default=512)
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--max-prompt-length", type=int, default=1024)
    parser.add_argument("--max-completion-length", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=2)
    parser.add_argument("--logging-steps", type=int, default=1)
    parser.add_argument("--save-steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--random-prefix-max", type=int, default=4)
    parser.add_argument("--exploration-rate", type=float, default=0.35)
    parser.add_argument("--load-in-4bit", action="store_true", default=True)
    parser.add_argument("--no-load-in-4bit", dest="load_in_4bit", action="store_false")
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--optim", type=str, default="paged_adamw_8bit")
    parser.add_argument("--report-to", type=str, default="none")
    parser.add_argument("--save-merged-16bit", action="store_true")
    parser.add_argument("--skip-empty-stages", dest="skip_empty_stages", action="store_true", default=True)
    parser.add_argument("--no-skip-empty-stages", dest="skip_empty_stages", action="store_false")
    parser.add_argument("--hub-private", action="store_true")
    return parser.parse_args()


def train_argv(args: argparse.Namespace) -> list[str]:
    argv = [
        "train_grpo.py",
        "--model-name-or-path",
        args.model_name_or_path,
        "--output-dir",
        str(args.output_dir),
        "--stage-pools",
        args.stage_pools,
        "--stage-steps",
        args.stage_steps,
        "--num-prompts-per-stage",
        str(args.num_prompts_per_stage),
        "--max-seq-length",
        str(args.max_seq_length),
        "--max-prompt-length",
        str(args.max_prompt_length),
        "--max-completion-length",
        str(args.max_completion_length),
        "--learning-rate",
        str(args.learning_rate),
        "--beta",
        str(args.beta),
        "--num-generations",
        str(args.num_generations),
        "--temperature",
        str(args.temperature),
        "--top-p",
        str(args.top_p),
        "--per-device-train-batch-size",
        str(args.per_device_train_batch_size),
        "--gradient-accumulation-steps",
        str(args.gradient_accumulation_steps),
        "--logging-steps",
        str(args.logging_steps),
        "--save-steps",
        str(args.save_steps),
        "--seed",
        str(args.seed),
        "--random-prefix-max",
        str(args.random_prefix_max),
        "--exploration-rate",
        str(args.exploration_rate),
        "--lora-rank",
        str(args.lora_rank),
        "--lora-alpha",
        str(args.lora_alpha),
        "--lora-dropout",
        str(args.lora_dropout),
        "--optim",
        args.optim,
        "--report-to",
        args.report_to,
    ]
    argv.append("--load-in-4bit" if args.load_in_4bit else "--no-load-in-4bit")
    if args.save_merged_16bit:
        argv.append("--save-merged-16bit")
    argv.append("--skip-empty-stages" if args.skip_empty_stages else "--no-skip-empty-stages")
    return argv


def write_model_card(args: argparse.Namespace, final_adapter: Path) -> None:
    readme = final_adapter / "README.md"
    content = (
        "# HMNE GRPO Adapter\n\n"
        f"- Warm-start model/adapter: `{args.model_name_or_path}`\n"
        f"- Curriculum: `{args.stage_pools}`\n"
        f"- Stage steps: `{args.stage_steps}`\n"
        f"- Prompts per stage: `{args.num_prompts_per_stage}`\n"
        f"- Group size: `{args.num_generations}`\n"
        f"- KL beta: `{args.beta}`\n"
        f"- Learning rate: `{args.learning_rate}`\n"
        f"- Seed: `{args.seed}`\n"
    )
    readme.write_text(content, encoding="utf-8")


def _stage_sort_key(path: Path) -> tuple[int, str]:
    parts = path.name.split("_", 2)
    if len(parts) >= 2 and parts[0] == "stage" and parts[1].isdigit():
        return int(parts[1]), path.name
    return 9999, path.name


def _find_trainer_state(stage_dir: Path) -> Path | None:
    """TRL/HF `Trainer` writes `trainer_state.json` under the stage output dir *or* under ``checkpoint-*/``."""
    direct = stage_dir / "trainer_state.json"
    if direct.is_file():
        return direct
    candidates = list(stage_dir.glob("checkpoint-*/trainer_state.json"))
    if not candidates:
        return None

    def checkpoint_step(p: Path) -> int:
        name = p.parent.name
        if not name.startswith("checkpoint-"):
            return -1
        tail = name.removeprefix("checkpoint-")
        try:
            return int(tail)
        except ValueError:
            return -1

    return max(candidates, key=checkpoint_step)


def collect_training_metrics(output_dir: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    stage_dirs = sorted(output_dir.glob("stage_*_*"), key=_stage_sort_key)
    for stage_dir in stage_dirs:
        trainer_state = _find_trainer_state(stage_dir)
        if trainer_state is None:
            continue
        payload = json.loads(trainer_state.read_text(encoding="utf-8"))
        stage_name = stage_dir.name
        for entry in payload.get("log_history", []):
            numeric = {
                key: float(value)
                for key, value in entry.items()
                if isinstance(value, (int, float)) and key not in {"total_flos"}
            }
            if not numeric:
                continue
            numeric["stage"] = stage_name
            numeric["stage_index"] = float(_stage_sort_key(stage_dir)[0])
            rows.append(numeric)

    for index, row in enumerate(rows, start=1):
        row["plot_step"] = float(index)
    return rows


def _metric_candidates(rows: list[dict[str, Any]]) -> list[str]:
    preferred = [
        "loss",
        "reward",
        "rewards/0",
        "hmne/r_combined",
        "hmne/r_utility",
        "hmne/format_failure_rate",
        "hmne/validity_failure_rate",
    ]
    available = {key for row in rows for key, value in row.items() if isinstance(value, float)}
    chosen = [key for key in preferred if key in available]
    if chosen:
        return chosen[:6]
    ignored = {"plot_step", "step", "epoch", "stage_index", "learning_rate", "grad_norm"}
    return sorted(key for key in available if key not in ignored)[:6]


def _polyline(points: list[tuple[float, float]]) -> str:
    return " ".join(f"{x:.1f},{y:.1f}" for x, y in points)


def write_training_plot(rows: list[dict[str, Any]], out_path: Path) -> None:
    metrics = _metric_candidates(rows)
    if not rows or not metrics:
        return

    panel_width = 760
    panel_height = 170
    margin_left = 80
    margin_right = 24
    margin_top = 34
    margin_bottom = 34
    width = panel_width
    height = panel_height * len(metrics)
    max_step = max(float(row["plot_step"]) for row in rows)
    min_step = min(float(row["plot_step"]) for row in rows)
    step_span = max(max_step - min_step, 1.0)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;font-size:12px;fill:#111} .axis{stroke:#bbb;stroke-width:1} .line{fill:none;stroke:#2563eb;stroke-width:2}</style>',
    ]
    for panel_index, metric in enumerate(metrics):
        top = panel_index * panel_height
        values = [(float(row["plot_step"]), float(row[metric])) for row in rows if metric in row]
        if not values:
            continue
        min_value = min(value for _, value in values)
        max_value = max(value for _, value in values)
        value_span = max(max_value - min_value, 1e-9)
        plot_left = margin_left
        plot_right = panel_width - margin_right
        plot_top = top + margin_top
        plot_bottom = top + panel_height - margin_bottom
        points = [
            (
                plot_left + ((step - min_step) / step_span) * (plot_right - plot_left),
                plot_bottom - ((value - min_value) / value_span) * (plot_bottom - plot_top),
            )
            for step, value in values
        ]
        parts.extend(
            [
                f'<text x="{plot_left}" y="{top + 20}">{metric}</text>',
                f'<text x="8" y="{plot_top + 4}">{max_value:.3g}</text>',
                f'<text x="8" y="{plot_bottom + 4}">{min_value:.3g}</text>',
                f'<line class="axis" x1="{plot_left}" y1="{plot_bottom}" x2="{plot_right}" y2="{plot_bottom}"/>',
                f'<line class="axis" x1="{plot_left}" y1="{plot_top}" x2="{plot_left}" y2="{plot_bottom}"/>',
                f'<polyline class="line" points="{_polyline(points)}"/>',
            ]
        )
    parts.append("</svg>")
    out_path.write_text("\n".join(parts), encoding="utf-8")


def write_training_artifacts(output_dir: Path, final_adapter: Path) -> None:
    rows = collect_training_metrics(output_dir)
    if not rows:
        print("No trainer_state metrics found; skipping training plot export.")
        return

    metrics_path = final_adapter / "training_metrics.json"
    plot_path = final_adapter / "training_curves.svg"
    metrics_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    write_training_plot(rows, plot_path)
    print(f"wrote training metrics to {metrics_path}")
    if plot_path.exists():
        print(f"wrote training plot to {plot_path}")


def _try_upload(api: Any, repo_id: str, folder_path: Path, private: bool, commit_message: str) -> None:
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(folder_path),
        commit_message=commit_message,
    )


def _rescue_repo_id(api: Any) -> str | None:
    import time

    try:
        info = api.whoami()
    except Exception as exc:
        print(f"  ! whoami() failed; cannot construct rescue target: {exc}")
        return None
    user = info.get("name") if isinstance(info, dict) else None
    if not user:
        return None
    return f"{user}/hmne-grpo-rescue-{int(time.time())}"


def upload_outputs(args: argparse.Namespace, final_adapter: Path) -> None:
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)
    primary_url = f"https://huggingface.co/{args.output_repo}"
    try:
        _try_upload(api, args.output_repo, final_adapter, args.hub_private, "Upload HMNE GRPO adapter")
        print(f"OK uploaded adapter to {primary_url}")
        return
    except HfHubHTTPError as exc:
        status = exc.response.status_code if exc.response is not None else None
        if status not in (401, 403):
            raise
        print(
            f"  ! Primary upload to {args.output_repo} failed with HTTP {status}.\n"
            "  ! Attempting rescue upload to your personal namespace..."
        )

    rescue_id = _rescue_repo_id(api)
    if rescue_id is None:
        raise SystemExit(
            "Rescue upload aborted: HF_TOKEN cannot identify a user namespace. "
            f"The trained adapter is at {final_adapter} inside the job container but cannot be persisted."
        )

    try:
        _try_upload(api, rescue_id, final_adapter, True, "Rescue upload after primary destination 401/403")
    except HfHubHTTPError as exc:
        raise SystemExit(
            f"Rescue upload to {rescue_id} also failed: {exc}. "
            "Mint a write-scoped token at https://huggingface.co/settings/tokens and re-run."
        ) from exc

    print(
        "RESCUE successful. The adapter was saved to a private rescue repo:\n"
        f"  rescue:  https://huggingface.co/{rescue_id}\n"
        f"  intended: {primary_url}"
    )


def main() -> None:
    args = parse_args()
    train_script = args.source_dir / "hmne" / "scripts" / "train_grpo.py"
    if not train_script.exists():
        raise SystemExit(f"HMNE source archive did not contain {train_script}")

    sys.path.insert(0, str(args.source_dir))
    previous_argv = sys.argv[:]
    try:
        sys.argv = train_argv(args)
        runpy.run_path(str(train_script), run_name="__main__")
    finally:
        sys.argv = previous_argv

    final_adapter = args.output_dir / "final_adapter"
    if not final_adapter.exists():
        raise SystemExit(f"GRPO finished without expected final adapter at {final_adapter}")
    write_training_artifacts(args.output_dir, final_adapter)
    write_model_card(args, final_adapter)
    upload_outputs(args, final_adapter)
    print(json.dumps({"output_repo": args.output_repo, "final_adapter": str(final_adapter)}))


if __name__ == "__main__":
    main()
