#!/usr/bin/env python3
"""Init Visibility Experiment: Disentangle Coordination vs Information Asymmetry.

2×2 factorial design:
  Factor 1: Agent mode — Single (1 agent, no bias) vs Split (2 agents, list/dict bias)
  Factor 2: __init__ visibility — Visible (full skeleton) vs Hidden (__init__ body → pass)

Conditions:
  1. single_vis: Single agent, full skeleton (= existing sensitivity single)
  2. single_hid: Single agent, __init__ stripped (NEW)
  3. split_vis:  Split agents with bias, __init__ VISIBLE (NEW)
  4. split_hid:  Split agents with bias, __init__ hidden (= existing sensitivity split)

Each condition × 4 spec levels (L0–L3) = 16 cells total.

Decomposition:
  Info effect   = vis − hid  (per agent mode)
  Coord effect  = single − split  (per visibility)
  Interaction   = info_single − info_split

Usage:
  python scripts/init_visibility_experiment.py --pilot     # 10 tasks
  python scripts/init_visibility_experiment.py --full      # 50 tasks
  python scripts/init_visibility_experiment.py --tasks ClassEval_49 ClassEval_74
  python scripts/init_visibility_experiment.py --model claude-sonnet-4-20250514
"""

from __future__ import annotations

import argparse
import ast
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
    strip_fences, _sanitize_code, _extract_class_name,
    _extract_class_docstring, _extract_method_sig,
)
from spec_sensitivity_experiment import (
    prepare_split_skeleton, _make_skeleton_parseable,
    load_task, get_full_tasks, PILOT_TASKS, results_dir, MODEL_SHORT, LEVELS,
)
from src.conflict_detector import ConflictDetector
from src.llm.client import LLMClient

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "claude-sonnet-4-20250514"
AMBIGCLASS_DIR = Path("data/ambigclass")


def init_vis_results_dir(model: str) -> Path:
    tag = MODEL_SHORT.get(model, model.split("-")[1] if "-" in model else model)
    return Path(f"data/init_visibility_results_{tag}")


# ---------------------------------------------------------------------------
# New system prompts
# ---------------------------------------------------------------------------

SINGLE_HIDDEN_SYSTEM = """\
You are an expert Python programmer. Implement all methods of the given class.
Define __init__ yourself with appropriate instance variables.
Return ONLY Python code, no explanation."""

AGENT_A_VIS_SYSTEM = """\
You are an expert Python programmer implementing part of a Python class.
Another developer implements the remaining methods.

Design convention: store collections as LISTS (sequential, ordered).
Use list of dicts for structured data. Iterate/filter to find entries.

IMPORTANT:
- Keep __init__ EXACTLY as provided
- Implement ONLY your assigned methods
- For other methods write: def method_name(self): pass
- Return ONLY Python code, no explanation"""

AGENT_B_VIS_SYSTEM = """\
You are an expert Python programmer implementing part of a Python class.
Another developer implements the remaining methods.

Design convention: store collections as DICTIONARIES (key-value mapping).
Map identifiers to data records for fast lookup and membership checks.

IMPORTANT:
- Keep __init__ EXACTLY as provided
- Implement ONLY your assigned methods
- For other methods write: def method_name(self): pass
- Return ONLY Python code, no explanation"""


# ---------------------------------------------------------------------------
# AST helpers
# ---------------------------------------------------------------------------


def _extract_init_source(code: str) -> str | None:
    """Extract full __init__ method source from code using AST."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    lines = code.split("\n")
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    return "\n".join(lines[item.lineno - 1:item.end_lineno])
    return None


# ---------------------------------------------------------------------------
# New implementation functions
# ---------------------------------------------------------------------------


async def implement_single_hidden(skeleton: str, task: dict, client: LLMClient) -> str:
    """Single agent with __init__ stripped — must define own data structures."""
    hidden_skel = prepare_split_skeleton(skeleton)
    prompt = f"Implement ALL methods:\n\n```python\n{hidden_skel}\n```\n\nReturn the complete class."
    raw = await client.complete(
        messages=[{"role": "user", "content": prompt}],
        system=SINGLE_HIDDEN_SYSTEM, max_tokens=4096, agent_name="single_hid",
    )
    return _sanitize_code(strip_fences(raw))


async def implement_group_visible(
    skeleton: str, task: dict, methods: list[str],
    client: LLMClient, agent_id: str,
) -> str:
    """Split agent with visible __init__ — biased but told to keep __init__ exactly."""
    vis_skel = _make_skeleton_parseable(skeleton)

    class_name = _extract_class_name(vis_skel)
    class_desc = _extract_class_docstring(vis_skel)
    init_source = _extract_init_source(vis_skel)

    assigned = []
    others = []
    for m in task["methods_info"]:
        name = m["method_name"]
        if name in methods:
            sig = _extract_method_sig(vis_skel, name)
            assigned.append(sig or f"    def {name}(self, ...): pass")
        else:
            others.append(name)

    system = AGENT_A_VIS_SYSTEM if agent_id == "agent_a" else AGENT_B_VIS_SYSTEM

    init_block = f"\nConstructor (keep EXACTLY as provided):\n{init_source}" if init_source else ""

    prompt = f"""\
Class: {class_name}
{f'Description: {class_desc}' if class_desc else ''}{init_block}

YOUR methods to implement:
{chr(10).join(assigned)}

Other methods (your collaborator implements them, you can call them):
{chr(10).join(f'    - {n}()' for n in others)}

Return the complete class with the __init__ exactly as shown and your implemented methods. Leave others as `pass`."""

    raw = await client.complete(
        messages=[{"role": "user", "content": prompt}],
        system=system, max_tokens=4096, temperature=0.7, agent_name=agent_id,
    )
    return _sanitize_code(strip_fences(raw))


# ---------------------------------------------------------------------------
# Per-level runner
# ---------------------------------------------------------------------------


async def run_task_level(
    task: dict, level: str, skeleton: str,
    group_a: list[str], group_b: list[str],
    client: LLMClient, detector: ConflictDetector,
    sensitivity_level: dict | None = None,
) -> dict:
    """Run all 4 conditions (single_vis, single_hid, split_vis, split_hid) at one spec level."""
    test_code = task["test"]
    imports = task["import_statement"]
    result = {}

    # --- 1. single_vis: reuse from sensitivity if available ---
    if sensitivity_level and "single" in sensitivity_level:
        result["single_vis"] = {
            "pass_rate": sensitivity_level["single"]["pass_rate"],
            "passed": sensitivity_level["single"]["passed"],
            "total": sensitivity_level["single"]["total"],
            "per_test": sensitivity_level["single"].get("per_test", {}),
            "reused": True,
        }
    else:
        single_vis_code = await implement_single(skeleton, task, client)
        t = run_tests(single_vis_code, test_code, imports)
        result["single_vis"] = {
            "pass_rate": t["pass_rate"], "passed": t["passed"],
            "total": t["total"], "per_test": t["per_test"],
        }

    # --- 2. single_hid: always new ---
    single_hid_code = await implement_single_hidden(skeleton, task, client)
    t = run_tests(single_hid_code, test_code, imports)
    result["single_hid"] = {
        "pass_rate": t["pass_rate"], "passed": t["passed"],
        "total": t["total"], "per_test": t["per_test"],
        "init_fields": _extract_init_fields(single_hid_code),
    }

    # --- 3. split_vis: always new ---
    code_a_vis, code_b_vis = await asyncio.gather(
        implement_group_visible(skeleton, task, group_a, client, "agent_a"),
        implement_group_visible(skeleton, task, group_b, client, "agent_b"),
    )
    merged_vis = naive_merge(code_a_vis, code_b_vis, _make_skeleton_parseable(skeleton))
    t = run_tests(merged_vis, test_code, imports)
    result["split_vis"] = {
        "pass_rate": t["pass_rate"], "passed": t["passed"],
        "total": t["total"], "per_test": t["per_test"],
    }

    # Conflict detection for split_vis
    aa_vis = detector.analyze_class(code_a_vis, "agent_a")
    ab_vis = detector.analyze_class(code_b_vis, "agent_b")
    ba = set(group_a) | {"__init__"}
    bb = set(group_b) | {"__init__"}
    conflicts_vis = detector.detect_conflicts(aa_vis, ab_vis, ba, bb)
    csummary_vis: dict[str, int] = {}
    for c in conflicts_vis:
        csummary_vis[c.conflict_type.value] = csummary_vis.get(c.conflict_type.value, 0) + 1
    result["split_vis_conflicts"] = {
        "num_conflicts": len(conflicts_vis), "types": csummary_vis,
    }
    result["split_vis_init_a"] = _extract_init_fields(code_a_vis)
    result["split_vis_init_b"] = _extract_init_fields(code_b_vis)

    # --- 4. split_hid: reuse from sensitivity if available ---
    if sensitivity_level and "split" in sensitivity_level:
        result["split_hid"] = {
            "pass_rate": sensitivity_level["split"]["pass_rate"],
            "passed": sensitivity_level["split"]["passed"],
            "total": sensitivity_level["split"]["total"],
            "per_test": sensitivity_level["split"].get("per_test", {}),
            "reused": True,
        }
        result["split_hid_conflicts"] = sensitivity_level.get("conflicts", {})
        result["split_hid_init_a"] = sensitivity_level.get("init_a", {})
        result["split_hid_init_b"] = sensitivity_level.get("init_b", {})
    else:
        split_skel = prepare_split_skeleton(skeleton)
        code_a_hid, code_b_hid = await asyncio.gather(
            implement_group(split_skel, task, group_a, client, "agent_a"),
            implement_group(split_skel, task, group_b, client, "agent_b"),
        )
        merged_hid = naive_merge(code_a_hid, code_b_hid, split_skel)
        t = run_tests(merged_hid, test_code, imports)
        result["split_hid"] = {
            "pass_rate": t["pass_rate"], "passed": t["passed"],
            "total": t["total"], "per_test": t["per_test"],
        }

        # Conflict detection for split_hid
        aa_hid = detector.analyze_class(code_a_hid, "agent_a")
        ab_hid = detector.analyze_class(code_b_hid, "agent_b")
        conflicts_hid = detector.detect_conflicts(aa_hid, ab_hid, ba, bb)
        csummary_hid: dict[str, int] = {}
        for c in conflicts_hid:
            csummary_hid[c.conflict_type.value] = csummary_hid.get(c.conflict_type.value, 0) + 1
        result["split_hid_conflicts"] = {
            "num_conflicts": len(conflicts_hid), "types": csummary_hid,
        }
        result["split_hid_init_a"] = _extract_init_fields(code_a_hid)
        result["split_hid_init_b"] = _extract_init_fields(code_b_hid)

    return result


# ---------------------------------------------------------------------------
# Task runner (all 4 levels)
# ---------------------------------------------------------------------------


async def run_task(
    task: dict, client: LLMClient, detector: ConflictDetector,
    sensitivity_data: dict | None = None,
) -> dict:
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
        sensitivity_level = None
        if sensitivity_data and "levels" in sensitivity_data:
            sensitivity_level = sensitivity_data["levels"].get(level)

        print(f"\n  --- {level} ---")
        lr = await run_task_level(
            task, level, skeleton, group_a, group_b,
            client, detector, sensitivity_level,
        )
        result["levels"][level] = lr

        sv = lr["single_vis"]["pass_rate"]
        sh = lr["single_hid"]["pass_rate"]
        spv = lr["split_vis"]["pass_rate"]
        sph = lr["split_hid"]["pass_rate"]
        nc_vis = lr["split_vis_conflicts"].get("num_conflicts", 0)
        nc_hid = lr["split_hid_conflicts"].get("num_conflicts", 0)

        reused_sv = " (reused)" if lr["single_vis"].get("reused") else ""
        reused_sph = " (reused)" if lr["split_hid"].get("reused") else ""

        print(f"  S_vis: {sv:.0%}{reused_sv}  S_hid: {sh:.0%}  "
              f"Sp_vis: {spv:.0%}  Sp_hid: {sph:.0%}{reused_sph}")
        print(f"  Conflicts vis: {nc_vis}  hid: {nc_hid}")
        print(f"  Info(S): {(sv-sh)*100:+.1f}pp  Info(Sp): {(spv-sph)*100:+.1f}pp  "
              f"Coord(V): {(sv-spv)*100:+.1f}pp  Coord(H): {(sh-sph)*100:+.1f}pp")

    return result


# ---------------------------------------------------------------------------
# Experiment loop
# ---------------------------------------------------------------------------


def _load_sensitivity_data(task_id: str, model: str) -> dict | None:
    """Try to load cached sensitivity results for reuse."""
    sens_dir = results_dir(model)
    ckpt = sens_dir / f"{task_id}.json"
    if ckpt.exists():
        with open(ckpt) as f:
            return json.load(f)
    return None


async def run_experiment(task_ids: list[str], model: str):
    rdir = init_vis_results_dir(model)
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
                f"{lv}={cached['levels'][lv]['split_vis']['pass_rate']:.0%}v/"
                f"{cached['levels'][lv]['split_hid']['pass_rate']:.0%}h"
                for lv in LEVELS if lv in cached.get("levels", {})
            )
            print(f"\n  {tid}: [CACHED] {lvls}")
            continue

        # Try to reuse sensitivity data
        sensitivity_data = _load_sensitivity_data(tid, model)
        if sensitivity_data:
            print(f"  (reusing sensitivity data for {tid})")

        r = await run_task(task, client, detector, sensitivity_data)
        if r.get("skipped"):
            continue

        task_cost = client.total_cost - cost
        r["cost"] = task_cost
        cost = client.total_cost
        results.append(r)
        print(f"\n  Cost: ${task_cost:.2f} | Total: ${cost:.2f}")

        # Checkpoint (strip code to save space)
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


def print_summary(results: list[dict], total_cost: float, rdir: Path):
    valid = [r for r in results if not r.get("skipped") and "levels" in r]
    if not valid:
        print("\n  No results.")
        return

    print(f"\n{'='*70}")
    print("  INIT VISIBILITY EXPERIMENT RESULTS")
    print(f"{'='*70}")
    print(f"  Tasks: {len(valid)}")

    # Per-level 2×2 stats
    level_stats: dict[str, dict[str, float]] = {}
    for level in LEVELS:
        sv_vals = [r["levels"][level]["single_vis"]["pass_rate"]
                   for r in valid if level in r["levels"]]
        sh_vals = [r["levels"][level]["single_hid"]["pass_rate"]
                   for r in valid if level in r["levels"]]
        spv_vals = [r["levels"][level]["split_vis"]["pass_rate"]
                    for r in valid if level in r["levels"]]
        sph_vals = [r["levels"][level]["split_hid"]["pass_rate"]
                    for r in valid if level in r["levels"]]
        cv_vals = [r["levels"][level]["split_vis_conflicts"].get("num_conflicts", 0)
                   for r in valid if level in r["levels"]]
        ch_vals = [r["levels"][level]["split_hid_conflicts"].get("num_conflicts", 0)
                   for r in valid if level in r["levels"]]

        if sv_vals:
            n = len(sv_vals)
            sv = sum(sv_vals) / n
            sh = sum(sh_vals) / n
            spv = sum(spv_vals) / n
            sph = sum(sph_vals) / n
            level_stats[level] = {
                "single_vis": sv, "single_hid": sh,
                "split_vis": spv, "split_hid": sph,
                "info_single": sv - sh, "info_split": spv - sph,
                "coord_vis": sv - spv, "coord_hid": sh - sph,
                "interaction": (sv - sh) - (spv - sph),
                "conflicts_vis": sum(cv_vals) / n,
                "conflicts_hid": sum(ch_vals) / n,
            }

    # 2×2 table per level
    print(f"\n  {'Level':<6} {'S_vis':>7} {'S_hid':>7} {'Sp_vis':>7} {'Sp_hid':>7} "
          f"{'InfoS':>7} {'InfoSp':>7} {'CoordV':>7} {'CoordH':>7} {'Inter':>7}")
    print(f"  {'-----':<6} {'-----':>7} {'-----':>7} {'------':>7} {'------':>7} "
          f"{'-----':>7} {'------':>7} {'------':>7} {'------':>7} {'-----':>7}")
    for level in LEVELS:
        if level in level_stats:
            s = level_stats[level]
            print(f"  {level:<6} {s['single_vis']:>6.1%} {s['single_hid']:>6.1%} "
                  f"{s['split_vis']:>6.1%} {s['split_hid']:>6.1%} "
                  f"{s['info_single']*100:>+6.1f}pp {s['info_split']*100:>+6.1f}pp "
                  f"{s['coord_vis']*100:>+6.1f}pp {s['coord_hid']*100:>+6.1f}pp "
                  f"{s['interaction']*100:>+6.1f}pp")

    # Decomposition averaged across levels
    if level_stats:
        avg = lambda key: sum(level_stats[l][key] for l in LEVELS if l in level_stats) / len(level_stats)
        print(f"\n  --- Decomposition (averaged across L0-L3) ---")
        print(f"  Info effect (single):    {avg('info_single')*100:+.1f}pp")
        print(f"  Info effect (split):     {avg('info_split')*100:+.1f}pp")
        print(f"  Coord effect (visible):  {avg('coord_vis')*100:+.1f}pp")
        print(f"  Coord effect (hidden):   {avg('coord_hid')*100:+.1f}pp")
        print(f"  Interaction:             {avg('interaction')*100:+.1f}pp")

    # Conflict comparison
    print(f"\n  --- Conflicts ---")
    print(f"  {'Level':<8} {'C_vis':>8} {'C_hid':>8} {'Δ':>8}")
    for level in LEVELS:
        if level in level_stats:
            s = level_stats[level]
            cv, ch = s["conflicts_vis"], s["conflicts_hid"]
            print(f"  {level:<8} {cv:>7.1f} {ch:>7.1f} {cv - ch:>+7.1f}")

    # Hypothesis checks
    print(f"\n  --- Hypothesis Checks ---")
    if level_stats:
        # H5: split_vis > split_hid? (init visibility helps split agents)
        avg_spv = sum(level_stats[l]["split_vis"] for l in LEVELS if l in level_stats) / len(level_stats)
        avg_sph = sum(level_stats[l]["split_hid"] for l in LEVELS if l in level_stats) / len(level_stats)
        print(f"  H5: split_vis > split_hid?   "
              f"{'YES' if avg_spv > avg_sph else 'NO'} "
              f"({avg_spv:.1%} vs {avg_sph:.1%}, Δ={avg_spv - avg_sph:+.1%})")

        # H6: conflicts_vis < conflicts_hid?
        avg_cv = sum(level_stats[l]["conflicts_vis"] for l in LEVELS if l in level_stats) / len(level_stats)
        avg_ch = sum(level_stats[l]["conflicts_hid"] for l in LEVELS if l in level_stats) / len(level_stats)
        print(f"  H6: conflicts_vis < hid?     "
              f"{'YES' if avg_cv < avg_ch else 'NO'} "
              f"({avg_cv:.1f} vs {avg_ch:.1f})")

        # H7: interaction ≈ 0? (effects additive) or interaction >> 0? (effects compound)
        avg_int = sum(level_stats[l]["interaction"] for l in LEVELS if l in level_stats) / len(level_stats)
        additive = abs(avg_int) < 0.05
        print(f"  H7: interaction ≈ 0?         "
              f"{'YES (additive)' if additive else 'NO (compounding)'} "
              f"({avg_int*100:+.1f}pp)")

    # Per-task table
    print(f"\n  {'Task':<18}", end="")
    for level in LEVELS:
        print(f" {level + '_SV':>7} {level + '_SH':>7} {level + '_SpV':>7} {level + '_SpH':>7}", end="")
    print()
    print(f"  {'-' * 16:<18}", end="")
    for _ in LEVELS:
        print(f" {'-' * 7:>7} {'-' * 7:>7} {'-' * 7:>7} {'-' * 7:>7}", end="")
    print()
    for r in valid:
        print(f"  {r['task_id']:<18}", end="")
        for level in LEVELS:
            if level in r.get("levels", {}):
                lr = r["levels"][level]
                print(f" {lr['single_vis']['pass_rate']:>6.0%}"
                      f" {lr['single_hid']['pass_rate']:>6.0%}"
                      f" {lr['split_vis']['pass_rate']:>6.0%}"
                      f" {lr['split_hid']['pass_rate']:>6.0%}", end="")
            else:
                print(f" {'N/A':>7} {'N/A':>7} {'N/A':>7} {'N/A':>7}", end="")
        print()

    print(f"\n  Total cost: ${total_cost:.2f}")

    # Save summary JSON
    summary = {
        "n": len(valid),
        "level_stats": {
            l: {k: round(v, 4) for k, v in s.items()}
            for l, s in level_stats.items()
        },
        "decomposition": {
            "info_single": round(sum(level_stats[l]["info_single"] for l in LEVELS if l in level_stats) / max(len(level_stats), 1), 4),
            "info_split": round(sum(level_stats[l]["info_split"] for l in LEVELS if l in level_stats) / max(len(level_stats), 1), 4),
            "coord_vis": round(sum(level_stats[l]["coord_vis"] for l in LEVELS if l in level_stats) / max(len(level_stats), 1), 4),
            "coord_hid": round(sum(level_stats[l]["coord_hid"] for l in LEVELS if l in level_stats) / max(len(level_stats), 1), 4),
            "interaction": round(sum(level_stats[l]["interaction"] for l in LEVELS if l in level_stats) / max(len(level_stats), 1), 4),
        } if level_stats else {},
        "per_task": [{
            "id": r["task_id"],
            **{f"{l}_single_vis": round(r["levels"][l]["single_vis"]["pass_rate"], 4)
               for l in LEVELS if l in r["levels"]},
            **{f"{l}_single_hid": round(r["levels"][l]["single_hid"]["pass_rate"], 4)
               for l in LEVELS if l in r["levels"]},
            **{f"{l}_split_vis": round(r["levels"][l]["split_vis"]["pass_rate"], 4)
               for l in LEVELS if l in r["levels"]},
            **{f"{l}_split_hid": round(r["levels"][l]["split_hid"]["pass_rate"], 4)
               for l in LEVELS if l in r["levels"]},
            **{f"{l}_conflicts_vis": r["levels"][l]["split_vis_conflicts"].get("num_conflicts", 0)
               for l in LEVELS if l in r["levels"]},
            **{f"{l}_conflicts_hid": r["levels"][l]["split_hid_conflicts"].get("num_conflicts", 0)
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
    p = argparse.ArgumentParser(description="Init Visibility Experiment")
    p.add_argument("--pilot", action="store_true",
                   help="Run 10-task pilot")
    p.add_argument("--full", action="store_true",
                   help="Run full 50-task experiment")
    p.add_argument("--tasks", nargs="+", help="Specific task IDs")
    p.add_argument("--model", default=DEFAULT_MODEL,
                   help="Model to use (default: claude-sonnet-4-20250514)")
    args = p.parse_args()

    if args.tasks:
        ids = args.tasks
    elif args.full:
        ids = get_full_tasks()
    else:
        ids = PILOT_TASKS

    # Count calls: per task × 4 levels × 3 new calls (single_hid + 2× split_vis)
    # If sensitivity data is available, single_vis and split_hid are reused (saves 3/level)
    sens_dir = results_dir(args.model)
    n_reusable = sum(1 for tid in ids if (sens_dir / f"{tid}.json").exists())
    new_calls = len(ids) * 4 * 3  # single_hid + 2× split_vis agents always new
    saved_calls = n_reusable * 4 * 3  # single_vis + 2× split_hid reused

    print(f"Init Visibility Experiment")
    print(f"  Model: {args.model}")
    print(f"  {len(ids)} tasks × 4 levels × 4 conditions = {len(ids) * 16} cells")
    print(f"  New LLM calls: {new_calls} (reusing {n_reusable}/{len(ids)} tasks from sensitivity)")
    print(f"  Output: {init_vis_results_dir(args.model)}")
    print(f"  Tasks: {ids}")
    asyncio.run(run_experiment(ids, model=args.model))


if __name__ == "__main__":
    main()
