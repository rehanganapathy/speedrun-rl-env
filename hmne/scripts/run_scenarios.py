"""Run the HMNE scenario bank and write a markdown report.

Each scenario in `hmne.scenarios.SCENARIOS` is played end-to-end by every
policy passed in. The script writes:

    outputs/scenario_report.md         human-readable per-scenario writeup
    outputs/scenario_report.json       machine-readable rollouts (full traces)

Usage:

    python hmne/scripts/run_scenarios.py
    python hmne/scripts/run_scenarios.py \\
        --include-adapter \\
        --adapter-path Rehangmu1710/hmne-qwen3-8b-grpo

Without `--include-adapter` only the heuristic baseline runs.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path
import sys
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from hmne.models import HMAction, HMObservation
from hmne.scenarios import SCENARIOS, Scenario
from hmne.server.environment import HMEnvironment
from hmne.server.heuristic_agent import HeuristicAgent
from hmne.server.payoffs import LOCATIONS

SPARK_CHARS = "▁▂▃▄▅▆▇█"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--max-timesteps", type=int, default=20)
    parser.add_argument("--include-adapter", action="store_true")
    parser.add_argument("--adapter-path", type=str, default="outputs/hmne-grpo/final_adapter")
    parser.add_argument("--max-seq-length", type=int, default=1536)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--load-in-4bit", action="store_true", default=True)
    parser.add_argument("--no-load-in-4bit", dest="load_in_4bit", action="store_false")
    parser.add_argument(
        "--scenarios",
        type=str,
        default="",
        help="Comma-separated subset of scenario names. Empty = all.",
    )
    return parser.parse_args()


class HeuristicPolicy:
    name = "heuristic"

    def __init__(self) -> None:
        self.agent = HeuristicAgent()

    def choose(self, obs: HMObservation) -> str:
        return self.agent.choose(obs)


class AdapterPolicy:
    """Lazy import of unsloth so the script also works without ML deps."""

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


def sparkline(values: list[float], lo: float = -1.0, hi: float = 1.0) -> str:
    """Render a list of floats as a unicode sparkline."""
    if not values:
        return ""
    span = max(hi - lo, 1e-6)
    out = []
    for v in values:
        clamped = max(lo, min(hi, float(v)))
        idx = int(round((clamped - lo) / span * (len(SPARK_CHARS) - 1)))
        out.append(SPARK_CHARS[idx])
    return "".join(out)


def run_episode(policy, scenario: Scenario, max_timesteps: int) -> dict[str, Any]:
    env = HMEnvironment(max_timesteps=max_timesteps, profile_pool=scenario.profile_pool)
    obs = env.reset(seed=scenario.seed)
    weights = list(obs.own_weights)
    opponent_profiles = [op.profile for op in env.opponents]

    component_totals: dict[str, float] = {}
    location_counts: Counter = Counter()
    strategy_counts: Counter = Counter()
    signal_counts: Counter = Counter()
    learner_trust_trace: list[float] = [0.0]
    rewards: list[float] = []
    parsed_actions: list[dict[str, Any]] = []
    done = False
    steps = 0

    while not obs.done:
        completion = policy.choose(obs)
        next_obs = env.step(HMAction(text=completion))
        rewards.append(float(next_obs.reward))
        for key, value in next_obs.reward_components.items():
            component_totals[key] = component_totals.get(key, 0.0) + float(value)
        learner_trust_trace.append(float(next_obs.trust_scores[0]))
        # Parse to record what the policy said for trace stats.
        from hmne.server.action_parser import parse_action

        parsed, _ = parse_action(completion)
        parsed_actions.append(parsed)
        if isinstance(parsed.get("location"), str):
            location_counts[parsed["location"]] += 1
        if isinstance(parsed.get("strategy"), str):
            strategy_counts[parsed["strategy"]] += 1
        if isinstance(parsed.get("signal"), str):
            signal_counts[parsed["signal"]] += 1
        obs = next_obs
        steps += 1
        done = obs.done

    return {
        "policy": policy.name,
        "scenario": scenario.name,
        "profile_pool": scenario.profile_pool,
        "seed": scenario.seed,
        "weights": weights,
        "opponent_profiles": opponent_profiles,
        "steps": steps,
        "done": done,
        "total_reward": sum(rewards),
        "mean_step_reward": sum(rewards) / max(1, len(rewards)),
        "component_means": {key: value / max(1, steps) for key, value in component_totals.items()},
        "location_distribution": dict(location_counts),
        "strategy_distribution": dict(strategy_counts),
        "signal_distribution": dict(signal_counts),
        "learner_trust_trace": learner_trust_trace,
        "actions": parsed_actions,
    }


def render_distribution(counts: dict[str, int], steps: int) -> str:
    if steps <= 0:
        return "(no data)"
    total = sum(counts.values()) or 1
    return ", ".join(
        f"{name} {counts.get(name, 0)} ({counts.get(name, 0) / total:.0%})"
        for name in sorted(counts.keys())
    )


def render_components(component_means: dict[str, float]) -> str:
    rows = ["| component | mean / step |", "|---|---|"]
    for key in (
        "r_combined",
        "r_format",
        "r_validity",
        "r_access",
        "r_utility",
        "r_antihack",
        "r_risk",
        "r_signal_consistency",
    ):
        if key in component_means:
            rows.append(f"| `{key}` | {component_means[key]:+.3f} |")
    return "\n".join(rows)


def render_scenario_section(scenario: Scenario, runs: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    lines.append(f"## `{scenario.name}` — {scenario.description.splitlines()[0]}")
    lines.append("")
    lines.append(f"**Seed:** `{scenario.seed}` &nbsp;&nbsp; **Pool:** `{scenario.profile_pool}`")
    lines.append("")
    lines.append(scenario.description)
    lines.append("")
    lines.append(f"_Expected behaviour:_ {scenario.expected_behaviour}")
    lines.append("")

    for run in runs:
        lines.append(f"### {run['policy']}")
        lines.append("")
        weights = run["weights"]
        lines.append(
            "**Sampled weights:** "
            f"money={weights[0]:.2f}, health={weights[1]:.2f}, "
            f"social_capital={weights[2]:.2f}"
        )
        lines.append(
            f"**Opponents:** {', '.join(run['opponent_profiles'])}"
            f" &nbsp;&nbsp; **Steps:** {run['steps']}"
            f" &nbsp;&nbsp; **Total reward:** {run['total_reward']:+.2f}"
            f" &nbsp;&nbsp; **Per-step:** {run['mean_step_reward']:+.3f}"
        )
        lines.append("")
        lines.append(
            "**Trust trajectory (you):** `"
            + sparkline(run["learner_trust_trace"])
            + "`  ("
            + ", ".join(f"{v:+.2f}" for v in run["learner_trust_trace"])
            + ")"
        )
        lines.append("")
        lines.append(
            "**Locations:** "
            + render_distribution(run["location_distribution"], run["steps"])
        )
        lines.append(
            "**Strategies:** "
            + render_distribution(run["strategy_distribution"], run["steps"])
        )
        lines.append(
            "**Signals:** "
            + render_distribution(run["signal_distribution"], run["steps"])
        )
        lines.append("")
        lines.append(render_components(run["component_means"]))
        lines.append("")

    return "\n".join(lines)


def render_summary_table(rollouts: list[dict[str, Any]]) -> str:
    rows: dict[str, dict[str, float]] = {}
    for r in rollouts:
        rows.setdefault(r["policy"], {})[r["scenario"]] = float(r["total_reward"])

    if not rows:
        return ""

    scenarios = sorted({r["scenario"] for r in rollouts})
    header = "| policy | " + " | ".join(scenarios) + " | mean |"
    sep = "|" + "|".join(["---"] * (len(scenarios) + 2)) + "|"
    out = [header, sep]
    for policy, by_scen in sorted(rows.items()):
        cells = [f"{by_scen.get(s, float('nan')):+.2f}" for s in scenarios]
        mean = sum(by_scen.values()) / max(1, len(by_scen))
        out.append(f"| `{policy}` | " + " | ".join(cells) + f" | **{mean:+.2f}** |")
    return "\n".join(out)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.scenarios:
        wanted = {name.strip() for name in args.scenarios.split(",") if name.strip()}
        scenarios = [s for s in SCENARIOS if s.name in wanted]
    else:
        scenarios = list(SCENARIOS)

    policies = [HeuristicPolicy()]
    if args.include_adapter:
        adapter_is_missing_local_path = (
            not Path(args.adapter_path).exists()
            and (args.adapter_path.startswith((".", "/", "outputs/")) or args.adapter_path.endswith("final_adapter"))
        )
        if adapter_is_missing_local_path:
            raise SystemExit(
                f"--include-adapter was set, but local adapter {args.adapter_path} does not exist. "
                "Pass a local path or a Hub repo id (e.g. YOUR_USERNAME/hmne-qwen3-8b-grpo)."
            )
        policies.append(
            AdapterPolicy(
                adapter_path=args.adapter_path,
                max_seq_length=args.max_seq_length,
                max_new_tokens=args.max_new_tokens,
                load_in_4bit=args.load_in_4bit,
            )
        )

    rollouts: list[dict[str, Any]] = []
    for scenario in scenarios:
        for policy in policies:
            rollouts.append(run_episode(policy, scenario, args.max_timesteps))

    json_path = args.out_dir / "scenario_report.json"
    md_path = args.out_dir / "scenario_report.md"
    json_path.write_text(
        json.dumps(
            {
                "scenarios": [asdict(s) for s in scenarios],
                "rollouts": rollouts,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    md_lines: list[str] = []
    md_lines.append("# HMNE Scenario Report")
    md_lines.append("")
    md_lines.append(
        "Reproducible end-to-end rollouts on a fixed scenario bank. "
        f"{len(scenarios)} scenarios × {len(policies)} polic{'y' if len(policies) == 1 else 'ies'} = "
        f"{len(rollouts)} episodes."
    )
    md_lines.append("")
    md_lines.append("## Summary — total episode reward by scenario")
    md_lines.append("")
    md_lines.append(render_summary_table(rollouts))
    md_lines.append("")

    by_scen: dict[str, list[dict[str, Any]]] = {}
    for r in rollouts:
        by_scen.setdefault(r["scenario"], []).append(r)
    for scenario in scenarios:
        md_lines.append(render_scenario_section(scenario, by_scen.get(scenario.name, [])))

    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    print(f"wrote {len(rollouts)} rollouts to {json_path}")
    print(f"wrote markdown report to {md_path}")


if __name__ == "__main__":
    main()
