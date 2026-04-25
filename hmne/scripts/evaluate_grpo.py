from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Protocol

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hmne.models import HMAction, HMObservation
from hmne.server.environment import HMEnvironment
from hmne.server.heuristic_agent import HeuristicAgent


class Policy(Protocol):
    name: str

    def choose(self, obs: HMObservation) -> str:
        ...


class HeuristicPolicy:
    name = "heuristic"

    def __init__(self) -> None:
        self.agent = HeuristicAgent()

    def choose(self, obs: HMObservation) -> str:
        return self.agent.choose(obs)


class AdapterPolicy:
    def __init__(self, adapter_path: str, max_seq_length: int, max_new_tokens: int, load_in_4bit: bool) -> None:
        import torch
        from unsloth import FastLanguageModel

        self.name = adapter_path.rstrip("/").split("/")[-1]
        self.max_new_tokens = max_new_tokens
        self.torch = torch
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=adapter_path,
            max_seq_length=max_seq_length,
            load_in_4bit=load_in_4bit,
        )
        FastLanguageModel.for_inference(self.model)

    def choose(self, obs: HMObservation) -> str:
        inputs = self.tokenizer(obs.rendered_prompt, return_tensors="pt").to(self.model.device)
        with self.torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        completion_ids = output_ids[0, inputs["input_ids"].shape[-1] :]
        return self.tokenizer.decode(completion_ids, skip_special_tokens=True).strip()


def parse_csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def parse_seed_csv(value: str) -> list[int]:
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate HMNE GRPO adapters on fixed seeds.")
    parser.add_argument("--adapter-path", type=str, default="outputs/hmne-grpo/final_adapter")
    parser.add_argument("--include-adapter", action="store_true", help="Load and evaluate --adapter-path if it exists.")
    parser.add_argument("--pools", type=str, default="easy,mixed,hard,deceptive")
    parser.add_argument("--seeds", type=str, default="3407,3408,3409")
    parser.add_argument("--max-timesteps", type=int, default=20)
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--load-in-4bit", action="store_true", default=True)
    parser.add_argument("--no-load-in-4bit", dest="load_in_4bit", action="store_false")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/plots"))
    return parser.parse_args()


def evaluate_episode(policy: Policy, profile_pool: str, seed: int, max_timesteps: int) -> dict[str, object]:
    env = HMEnvironment(max_timesteps=max_timesteps, profile_pool=profile_pool)
    obs = env.reset(seed=seed)
    total_reward = 0.0
    component_totals: dict[str, float] = {}
    steps = 0

    while not obs.done:
        action_text = policy.choose(obs)
        obs = env.step(HMAction(text=action_text))
        total_reward += float(obs.reward)
        for key, value in obs.reward_components.items():
            component_totals[key] = component_totals.get(key, 0.0) + float(value)
        steps += 1

    return {
        "policy": policy.name,
        "profile_pool": profile_pool,
        "seed": seed,
        "steps": steps,
        "total_reward": total_reward,
        "mean_reward": total_reward / max(steps, 1),
        "mean_components": {key: value / max(steps, 1) for key, value in component_totals.items()},
    }


def summarize(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        key = (str(row["policy"]), str(row["profile_pool"]))
        grouped.setdefault(key, []).append(row)

    summary = []
    for (policy, profile_pool), group in sorted(grouped.items()):
        summary.append(
            {
                "policy": policy,
                "profile_pool": profile_pool,
                "episodes": len(group),
                "mean_total_reward": sum(float(row["total_reward"]) for row in group) / len(group),
                "mean_step_reward": sum(float(row["mean_reward"]) for row in group) / len(group),
            }
        )
    return summary


def write_markdown_summary(
    rows: list[dict[str, object]],
    summary: list[dict[str, object]],
    out_path: Path,
) -> None:
    """Write a human-friendly markdown table side-by-side with grpo_eval_summary.json.

    The table compares each (policy, profile_pool) combination on mean total
    reward and mean per-step reward, plus a per-reward-component breakdown
    averaged across episodes.
    """
    lines: list[str] = []
    lines.append("# HMNE GRPO Evaluation")
    lines.append("")
    lines.append(
        f"{len(rows)} episodes across "
        f"{len({(r['policy'], r['profile_pool']) for r in rows})} (policy, pool) cells."
    )
    lines.append("")
    lines.append("## Headline — mean episode reward")
    lines.append("")
    lines.append("| policy | profile_pool | episodes | mean total reward | mean per-step |")
    lines.append("|---|---|---|---|---|")
    for row in summary:
        lines.append(
            f"| `{row['policy']}` | `{row['profile_pool']}` | {row['episodes']} | "
            f"{float(row['mean_total_reward']):+.2f} | "
            f"{float(row['mean_step_reward']):+.3f} |"
        )

    lines.append("")
    lines.append("## Per-component breakdown (mean per step)")
    lines.append("")
    component_keys = ["r_combined", "r_format", "r_validity", "r_access", "r_utility", "r_antihack", "r_risk", "r_signal_consistency"]
    header = "| policy | pool | " + " | ".join(f"`{k}`" for k in component_keys) + " |"
    sep = "|" + "|".join(["---"] * (len(component_keys) + 2)) + "|"
    lines.append(header)
    lines.append(sep)

    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault((str(row["policy"]), str(row["profile_pool"])), []).append(row)
    for (policy, pool), group in sorted(grouped.items()):
        component_means: dict[str, float] = {}
        for r in group:
            for key, value in (r.get("mean_components") or {}).items():
                component_means[key] = component_means.get(key, 0.0) + float(value)
        cells = []
        for key in component_keys:
            mean = component_means.get(key, 0.0) / max(1, len(group))
            cells.append(f"{mean:+.3f}")
        lines.append(f"| `{policy}` | `{pool}` | " + " | ".join(cells) + " |")

    out_path.write_text("\n".join(lines), encoding="utf-8")


def write_plot(summary: list[dict[str, object]], out_path: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"Skipping plot generation because matplotlib is unavailable: {exc}")
        return

    labels = [f"{row['policy']}:{row['profile_pool']}" for row in summary]
    values = [float(row["mean_total_reward"]) for row in summary]
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.2), 4))
    ax.bar(labels, values)
    ax.set_ylabel("Mean episode reward")
    ax.set_title("HMNE fixed-seed evaluation")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    policies: list[Policy] = [HeuristicPolicy()]
    if args.include_adapter:
        adapter_is_missing_local_path = (
            not Path(args.adapter_path).exists()
            and (args.adapter_path.startswith((".", "/", "outputs/")) or args.adapter_path.endswith("final_adapter"))
        )
        if adapter_is_missing_local_path:
            raise SystemExit(
                f"--include-adapter was set, but local adapter {args.adapter_path} does not exist. "
                "Pass a local path or a Hub repo id such as YOUR_USERNAME/hmne-qwen3-8b-grpo."
            )
        policies.append(
            AdapterPolicy(
                adapter_path=args.adapter_path,
                max_seq_length=args.max_seq_length,
                max_new_tokens=args.max_new_tokens,
                load_in_4bit=args.load_in_4bit,
            )
        )

    rows = [
        evaluate_episode(policy, profile_pool, seed, args.max_timesteps)
        for policy in policies
        for profile_pool in parse_csv(args.pools)
        for seed in parse_seed_csv(args.seeds)
    ]
    summary = summarize(rows)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.out_dir / "grpo_eval_summary.json"
    plot_path = args.out_dir / "grpo_eval_summary.png"
    md_path = args.out_dir / "grpo_eval_summary.md"
    result_path.write_text(json.dumps({"episodes": rows, "summary": summary}, indent=2), encoding="utf-8")
    write_markdown_summary(rows, summary, md_path)
    write_plot(summary, plot_path)
    print(f"wrote evaluation summary to {result_path}")
    print(f"wrote markdown summary to {md_path}")
    if plot_path.exists():
        print(f"wrote evaluation plot to {plot_path}")


if __name__ == "__main__":
    main()
