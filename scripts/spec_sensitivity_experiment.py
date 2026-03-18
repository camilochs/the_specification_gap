#!/usr/bin/env python3
"""Spec Sensitivity Experiment: Does specification completeness predict multi-agent integration success?

Independent variable: Spec level (L0, L1, L2, L3)
Conditions per level:
  1. Single(L_i): 1 agent, no bias, full skeleton at L_i (with __init__) -> ceiling
  2. Split(L_i):  2 biased agents, skeleton at L_i without __init__ body, naive merge
  3. Conflicts:   AST detection on split agents' code (zero cost)

Usage:
  python scripts/spec_sensitivity_experiment.py --pilot     # 10-task pilot (~$5)
  python scripts/spec_sensitivity_experiment.py --full      # 50-task full (~$25)
  python scripts/spec_sensitivity_experiment.py --tasks ClassEval_49 ClassEval_74
  python scripts/spec_sensitivity_experiment.py --full --model claude-haiku-4-5-20251001
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent))
sys.path.insert(0, str(SCRIPT_DIR))

from dotenv import load_dotenv
load_dotenv()

from conflict_experiment import (
    run_tests, split_task, naive_merge, _extract_init_fields,
    implement_single, implement_group,
)
from src.conflict_detector import ConflictDetector
from src.llm.client import LLMClient

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "claude-sonnet-4-20250514"
AMBIGCLASS_DIR = Path("data/ambigclass")
LEVELS = ["L0", "L1", "L2", "L3"]

MODEL_SHORT = {
    "claude-sonnet-4-20250514": "sonnet",
    "claude-haiku-4-5-20251001": "haiku",
}


def results_dir(model: str, run: int | None = None) -> Path:
    tag = MODEL_SHORT.get(model, model.split("-")[1] if "-" in model else model)
    suffix = f"_run{run}" if run is not None else ""
    return Path(f"data/sensitivity_results_{tag}{suffix}")

PILOT_TASKS = [
    "ClassEval_49", "ClassEval_74", "ClassEval_20", "ClassEval_4", "ClassEval_2",
    "ClassEval_95", "ClassEval_42", "ClassEval_43", "ClassEval_22", "ClassEval_71",
]


def get_full_tasks(min_methods: int = 3, max_tasks: int = 50) -> list[str]:
    """Get top tasks with most methods for full experiment."""
    tasks = []
    for f in sorted(AMBIGCLASS_DIR.glob("ClassEval_*.json")):
        with open(f) as fh:
            data = json.load(fh)
        n = len(data.get("methods_info", []))
        if n >= min_methods:
            tasks.append((data["task_id"], n))
    tasks.sort(key=lambda x: -x[1])
    return [t[0] for t in tasks[:max_tasks]]


# ---------------------------------------------------------------------------
# Skeleton manipulation
# ---------------------------------------------------------------------------


def _make_skeleton_parseable(skeleton: str) -> str:
    """Add `pass` to bare method stubs so ast.parse works on all spec levels."""
    lines = skeleton.split("\n")
    result = []
    for i, line in enumerate(lines):
        result.append(line)
        stripped = line.lstrip()
        if stripped.startswith("def ") and stripped.endswith(":"):
            indent = len(line) - len(stripped)
            has_body = False
            for j in range(i + 1, len(lines)):
                if lines[j].strip():
                    has_body = (len(lines[j]) - len(lines[j].lstrip())) > indent
                    break
            if not has_body:
                result.append(" " * (indent + 4) + "pass")
    return "\n".join(result)


def strip_init_body(skeleton: str) -> str:
    """Replace __init__ body with `pass` -- agents must choose data structures themselves."""
    lines = skeleton.split("\n")
    new_lines = []
    i = 0
    while i < len(lines):
        stripped = lines[i].lstrip()
        if stripped.startswith("def __init__"):
            init_indent = len(lines[i]) - len(stripped)
            new_lines.append(lines[i])
            new_lines.append(" " * (init_indent + 4) + "pass")
            i += 1
            while i < len(lines):
                if lines[i].strip() == "":
                    i += 1
                    continue
                if (len(lines[i]) - len(lines[i].lstrip())) > init_indent:
                    i += 1
                else:
                    break
            new_lines.append("")
        else:
            new_lines.append(lines[i])
            i += 1
    return "\n".join(new_lines)


def prepare_split_skeleton(skeleton: str) -> str:
    """Strip __init__ body and ensure AST-parseable."""
    return _make_skeleton_parseable(strip_init_body(skeleton))


# ---------------------------------------------------------------------------
# Task loading
# ---------------------------------------------------------------------------


def load_task(task_id: str) -> dict | None:
    """Load task with all 4 skeleton levels."""
    path = AMBIGCLASS_DIR / f"{task_id}.json"
    if not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    return {
        "task_id": data["task_id"],
        "class_name": data["class_name"],
        "skeleton_l0": data["L0_skeleton"],
        "skeleton_l1": data["L1_skeleton"],
        "skeleton_l2": data["L2_skeleton"],
        "skeleton_l3": data["L3_skeleton"],
        "test": data["original_test"],
        "import_statement": data.get("import_statement", []),
        "methods_info": data["methods_info"],
    }


# ---------------------------------------------------------------------------
# Per-level runner
# ---------------------------------------------------------------------------


async def run_task_level(
    task: dict, level: str, skeleton: str,
    group_a: list[str], group_b: list[str],
    client: LLMClient, detector: ConflictDetector,
) -> dict:
    """Run Single + Split + Detect at one spec level."""
    test_code = task["test"]
    imports = task["import_statement"]
    result = {}

    # Single: full skeleton WITH __init__
    single_code = await implement_single(skeleton, task, client)
    t = run_tests(single_code, test_code, imports)
    result["single"] = {
        "pass_rate": t["pass_rate"], "passed": t["passed"],
        "total": t["total"], "per_test": t["per_test"],
    }

    # Split: skeleton WITHOUT __init__ body (parseable for AST extraction)
    split_skel = prepare_split_skeleton(skeleton)
    code_a, code_b = await asyncio.gather(
        implement_group(split_skel, task, group_a, client, "agent_a"),
        implement_group(split_skel, task, group_b, client, "agent_b"),
    )

    # Naive merge
    merged = naive_merge(code_a, code_b, split_skel)
    t = run_tests(merged, test_code, imports)
    result["split"] = {
        "pass_rate": t["pass_rate"], "passed": t["passed"],
        "total": t["total"], "per_test": t["per_test"],
    }

    # Conflict detection (zero cost)
    aa = detector.analyze_class(code_a, "agent_a")
    ab = detector.analyze_class(code_b, "agent_b")
    ba = set(group_a) | {"__init__"}
    bb = set(group_b) | {"__init__"}
    conflicts = detector.detect_conflicts(aa, ab, ba, bb)
    csummary: dict[str, int] = {}
    for c in conflicts:
        csummary[c.conflict_type.value] = csummary.get(c.conflict_type.value, 0) + 1
    result["conflicts"] = {
        "num_conflicts": len(conflicts), "types": csummary,
        "details": [{"type": c.conflict_type.value, "location": c.location,
                     "description": c.description, "severity": c.severity}
                    for c in conflicts],
    }

    result["init_a"] = _extract_init_fields(code_a)
    result["init_b"] = _extract_init_fields(code_b)
    result["code"] = {
        "single": single_code, "agent_a": code_a,
        "agent_b": code_b, "merged": merged,
    }
    return result


# ---------------------------------------------------------------------------
# Task runner (all 4 levels)
# ---------------------------------------------------------------------------


async def run_task(task: dict, client: LLMClient, detector: ConflictDetector) -> dict:
    """Run all 4 spec levels for a single task."""
    tid = task["task_id"]
    print(f"\n{'='*60}")
    print(f"  {tid} ({task['class_name']})")
    print(f"{'='*60}")

    group_a, group_b = split_task(task)
    print(f"  A: {group_a}  |  B: {group_b}")
    if not group_b:
        return {"task_id": tid, "skipped": True}

    result = {
        "task_id": tid, "class_name": task["class_name"],
        "group_a": group_a, "group_b": group_b, "levels": {},
    }

    for level in LEVELS:
        skeleton = task[f"skeleton_{level.lower()}"]
        print(f"\n  --- {level} ---")
        lr = await run_task_level(
            task, level, skeleton, group_a, group_b, client, detector,
        )
        result["levels"][level] = lr

        s = lr["single"]["pass_rate"]
        sp = lr["split"]["pass_rate"]
        nc = lr["conflicts"]["num_conflicts"]
        print(f"  Single: {s:.0%}  Split: {sp:.0%}  "
              f"Gap: {(s-sp)*100:+.0f}pp  Conflicts: {nc}")
        print(f"  Init A: {lr['init_a']}")
        print(f"  Init B: {lr['init_b']}")

    return result


# ---------------------------------------------------------------------------
# Experiment loop
# ---------------------------------------------------------------------------


async def run_experiment(task_ids: list[str], model: str, run: int | None = None):
    rdir = results_dir(model, run=run)
    rdir.mkdir(parents=True, exist_ok=True)
    client = LLMClient(model=model)
    detector = ConflictDetector()

    results = []
    cost = 0.0

    for tid in task_ids:
        task = load_task(tid)
        if not task:
            print(f"\n  SKIP {tid}: not found")
            continue

        ckpt = rdir / f"{tid}.json"
        if ckpt.exists():
            with open(ckpt) as f:
                cached = json.load(f)
            results.append(cached)
            cost += cached.get("cost", 0)
            lvls = " ".join(
                f"{lv}={cached['levels'][lv]['split']['pass_rate']:.0%}"
                for lv in LEVELS if lv in cached.get("levels", {})
            )
            print(f"\n  {tid}: [CACHED] {lvls}")
            continue

        r = await run_task(task, client, detector)
        if r.get("skipped"):
            continue

        task_cost = client.total_cost - cost
        r["cost"] = task_cost
        cost = client.total_cost
        results.append(r)
        print(f"\n  Cost: ${task_cost:.2f} | Total: ${cost:.2f}")

        # Checkpoint (without code to save space)
        save = json.loads(json.dumps(r, default=str))
        for lv in LEVELS:
            if lv in save.get("levels", {}):
                save["levels"][lv].pop("code", None)
        with open(ckpt, "w") as f:
            json.dump(save, f, indent=2)

    print_summary(results, cost, rdir)


# ---------------------------------------------------------------------------
# Summary / analysis
# ---------------------------------------------------------------------------


def print_summary(results: list[dict], total_cost: float, rdir: Path = Path("data/sensitivity_results_sonnet")):
    valid = [r for r in results if not r.get("skipped") and "levels" in r]
    if not valid:
        print("\n  No results.")
        return

    print(f"\n{'='*70}")
    print("  SPEC SENSITIVITY RESULTS")
    print(f"{'='*70}")
    print(f"  Tasks: {len(valid)}")

    # Per-level aggregates
    level_stats: dict[str, dict[str, float]] = {}
    for level in LEVELS:
        singles = [r["levels"][level]["single"]["pass_rate"]
                   for r in valid if level in r["levels"]]
        splits = [r["levels"][level]["split"]["pass_rate"]
                  for r in valid if level in r["levels"]]
        conflicts = [r["levels"][level]["conflicts"]["num_conflicts"]
                     for r in valid if level in r["levels"]]
        if singles and splits:
            s_avg = sum(singles) / len(singles)
            sp_avg = sum(splits) / len(splits)
            level_stats[level] = {
                "single": s_avg, "split": sp_avg,
                "gap": s_avg - sp_avg,
                "conflicts": sum(conflicts) / len(conflicts),
            }

    # Main table
    print(f"\n  {'Level':<8} {'Single':>8} {'Split':>8} "
          f"{'Gap(pp)':>9} {'#Conflicts':>12}")
    print(f"  {'------':<8} {'------':>8} {'-----':>8} "
          f"{'-------':>9} {'----------':>12}")
    for level in LEVELS:
        if level in level_stats:
            s = level_stats[level]
            print(f"  {level:<8} {s['single']:>7.1%} {s['split']:>7.1%} "
                  f"{s['gap']*100:>+8.1f}pp {s['conflicts']:>11.1f}")

    # Hypothesis checks
    print(f"\n  --- Hypothesis Checks ---")
    if "L0" in level_stats:
        v = level_stats["L0"]["split"]
        print(f"  H1: Split(L0) > 50%?         "
              f"{'YES' if v > 0.50 else 'NO'} ({v:.1%})")
    if "L3" in level_stats:
        v = level_stats["L3"]["split"]
        print(f"  H2: Split(L3) ~ 0%?          "
              f"{'YES' if v < 0.10 else 'NO'} ({v:.1%})")
    if len(level_stats) >= 2:
        gaps = [level_stats[l]["gap"] for l in LEVELS if l in level_stats]
        mono = all(gaps[i] <= gaps[i + 1] + 0.001
                   for i in range(len(gaps) - 1))
        print(f"  H3: Gap monotonic L0->L3?     "
              f"{'YES' if mono else 'NO'} "
              f"({[f'{g*100:.1f}pp' for g in gaps]})")

        confs = [level_stats[l]["conflicts"]
                 for l in LEVELS if l in level_stats]
        cmono = all(confs[i] <= confs[i + 1] + 0.01
                    for i in range(len(confs) - 1))
        print(f"  H4: Conflicts monotonic?      "
              f"{'YES' if cmono else 'NO'} "
              f"({[f'{c:.1f}' for c in confs]})")

    # Per-task table
    print(f"\n  {'Task':<18}", end="")
    for level in LEVELS:
        print(f" {level + '_S':>6} {level + '_Sp':>6}", end="")
    print()
    print(f"  {'-' * 16:<18}", end="")
    for _ in LEVELS:
        print(f" {'-' * 6:>6} {'-' * 6:>6}", end="")
    print()
    for r in valid:
        print(f"  {r['task_id']:<18}", end="")
        for level in LEVELS:
            if level in r.get("levels", {}):
                s = r["levels"][level]["single"]["pass_rate"]
                sp = r["levels"][level]["split"]["pass_rate"]
                print(f" {s:>5.0%} {sp:>5.0%}", end="")
            else:
                print(f" {'N/A':>6} {'N/A':>6}", end="")
        print()

    # Conflict taxonomy per level
    print(f"\n  --- Conflict Taxonomy ---")
    for level in LEVELS:
        all_types: dict[str, int] = {}
        total = 0
        for r in valid:
            if level in r.get("levels", {}):
                for ct, n in r["levels"][level]["conflicts"].get("types", {}).items():
                    all_types[ct] = all_types.get(ct, 0) + n
                    total += n
        types_str = ", ".join(
            f"{k}: {v}" for k, v in
            sorted(all_types.items(), key=lambda x: -x[1])
        )
        print(f"  {level}: {total} total -- {types_str}")

    print(f"\n  Total cost: ${total_cost:.2f}")

    # Save summary JSON
    summary = {
        "n": len(valid),
        "level_stats": {
            l: {k: round(v, 4) for k, v in s.items()}
            for l, s in level_stats.items()
        },
        "per_task": [{
            "id": r["task_id"],
            **{f"{l}_single": round(r["levels"][l]["single"]["pass_rate"], 4)
               for l in LEVELS if l in r["levels"]},
            **{f"{l}_split": round(r["levels"][l]["split"]["pass_rate"], 4)
               for l in LEVELS if l in r["levels"]},
            **{f"{l}_conflicts": r["levels"][l]["conflicts"]["num_conflicts"]
               for l in LEVELS if l in r["levels"]},
        } for r in valid],
        "cost": round(total_cost, 2),
    }
    with open(rdir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  Summary saved to {rdir / 'summary.json'}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    p = argparse.ArgumentParser(description="Spec Sensitivity Experiment")
    p.add_argument("--pilot", action="store_true",
                   help="Run 10-task pilot (~$5)")
    p.add_argument("--full", action="store_true",
                   help="Run full 50-task experiment (~$25)")
    p.add_argument("--tasks", nargs="+", help="Specific task IDs")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help="Model to use (default: claude-sonnet-4-20250514)")
    p.add_argument("--run", type=int, default=None,
                   help="Run number for multi-run experiments (e.g., --run 2)")
    args = p.parse_args()

    if args.tasks:
        ids = args.tasks
    elif args.full:
        ids = get_full_tasks()
    else:
        ids = PILOT_TASKS

    n_calls = len(ids) * 4 * 3
    run_label = f" (run {args.run})" if args.run is not None else ""
    print(f"Spec Sensitivity Experiment{run_label}")
    print(f"  Model: {args.model}")
    print(f"  {len(ids)} tasks x 4 levels = {len(ids) * 4} conditions "
          f"({n_calls} LLM calls)")
    print(f"  Tasks: {ids}")
    asyncio.run(run_experiment(ids, model=args.model, run=args.run))


if __name__ == "__main__":
    main()
