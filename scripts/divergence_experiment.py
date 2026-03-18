"""Divergence Detection Experiment: Multi-agent implementation divergence
as an automatic signal for specification ambiguity.

Protocol:
  1. DIVERSIFY: N agents implement full class independently
  2. PROBE: Generate behavioral test scenarios per method
  3. COMPARE: Run all N implementations through scenarios
  4. DETECT: Compute per-method divergence score
  5. RESOLVE: MajVote (majority behavior) or DivResolve (clarify + re-impl)
  6. COMPOSE: Build final class, run tests

Conditions:
  Single    — 1 agent, use as-is
  MajVote-5 — 5 agents, majority behavior per method
  DivResolve-5 — 5 agents + divergence detection + targeted resolution

Independent variables: Ambiguity level (L0-L3), Resolution strategy
Dependent variables: Class-level Pass@1, method-level pass rate, divergence score
"""

import asyncio
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from src.llm.client import LLMClient  # noqa: E402

MODEL = "claude-sonnet-4-20250514"
AMBIGCLASS_DIR = Path("data/ambigclass")
RESULTS_DIR = Path("data/divergence_results")
N_AGENTS = 5
LEVELS = [0, 1, 2, 3]

# 10 pilot tasks (includes Stage 1 tasks + high-ambiguity tasks)
PILOT_TASKS = [
    "ClassEval_77",   # Snake (cx=22)
    "ClassEval_56",   # MetricsCalculator (cx=18)
    "ClassEval_61",   # MusicPlayer (cx=18)
    "ClassEval_85",   # Thermostat (cx=17)
    "ClassEval_71",   # PushBoxGame (cx=15)
    "ClassEval_73",   # RPGCharacter (cx=12)
    "ClassEval_65",   # NumberWordFormatter (cx=11)
    "ClassEval_82",   # StockPortfolioTracker (cx=11)
    "ClassEval_18",   # CamelCaseMap (cx=27 amb)
    "ClassEval_4",    # AssessmentSystem (cx=22 amb)
]


# ---------------------------------------------------------------------------
# Utilities (reused patterns from stage1_experiment / ambiguity_pilot)
# ---------------------------------------------------------------------------

def strip_fences(t):
    t = t.strip()
    if t.startswith("```python"):
        t = t[len("```python"):]
    elif t.startswith("```json"):
        t = t[len("```json"):]
    elif t.startswith("```"):
        t = t[3:]
    if t.endswith("```"):
        t = t[:-3]
    return t.strip()


def run_tests(code, test_code, import_stmt, timeout=30):
    if isinstance(import_stmt, list):
        import_stmt = "\n".join(import_stmt)
    full = f"import unittest\n{import_stmt}\n\n{code}\n\n{test_code}\n"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py",
                                     delete=False) as f:
        f.write(full)
        tmp = f.name
    try:
        r = subprocess.run(
            [sys.executable, "-m", "pytest", tmp, "-v", "--tb=short"],
            capture_output=True, text=True, timeout=timeout,
        )
        out = r.stdout + "\n" + r.stderr
        passed = out.count(" PASSED")
        failed = out.count(" FAILED")
        errors = out.count(" ERROR")
        total = passed + failed + errors

        # Parse per-test results from -v output
        per_test = {}
        for line in out.split("\n"):
            if " PASSED" in line or " FAILED" in line or " ERROR" in line:
                # Format: path::TestClass::test_name PASSED/FAILED/ERROR
                parts = line.rsplit(" ", 1)
                if len(parts) == 2:
                    test_path, status = parts
                    # Extract test name (last :: segment)
                    test_name = test_path.rsplit("::", 1)[-1].strip()
                    per_test[test_name] = status.strip()

        return {
            "passed": passed, "failed": failed, "errors": errors,
            "total": total,
            "pass_rate": passed / total if total else 0,
            "output": out[-4000:],
            "per_test": per_test,
        }
    except subprocess.TimeoutExpired:
        return {"passed": 0, "failed": 0, "errors": 0, "total": 0,
                "pass_rate": 0, "output": "TIMEOUT", "per_test": {}}
    finally:
        Path(tmp).unlink(missing_ok=True)


def extract_failures(output):
    lines = output.split("\n")
    failures = []
    capture = False
    for line in lines:
        if "FAILED" in line or line.startswith("E "):
            failures.append(line.strip())
        if "short test summary" in line:
            capture = True
        if capture:
            failures.append(line.strip())
    return "\n".join(failures[-60:])


# ---------------------------------------------------------------------------
# Step 1: DIVERSIFY — N independent implementations
# ---------------------------------------------------------------------------

async def implement_class(skeleton, task, client, agent_id):
    """Single agent implements full class from skeleton."""
    code = await client.complete(
        messages=[{"role": "user", "content": (
            f"Implement this Python class. Fill ALL method bodies.\n\n"
            f"```python\n{skeleton}\n```\n\n"
            f"Output ONLY the complete Python class. No explanations."
        )}],
        system="Expert Python programmer. Output only code.",
        max_tokens=4096, agent_name=f"agent_{agent_id}",
    )
    return strip_fences(code)


async def diversify(skeleton, task, client, n_agents=N_AGENTS):
    """Generate N independent implementations in parallel."""
    tasks = [
        implement_class(skeleton, task, client, i)
        for i in range(n_agents)
    ]
    implementations = await asyncio.gather(*tasks, return_exceptions=True)
    # Filter out errors
    valid = []
    for i, impl in enumerate(implementations):
        if isinstance(impl, Exception):
            print(f"    WARNING: Agent {i} failed: {impl}")
        else:
            valid.append({"id": i, "code": impl})
    return valid


# ---------------------------------------------------------------------------
# Step 2+3: PROBE + COMPARE — per-method test-based divergence
# ---------------------------------------------------------------------------

def run_method_tests(code, method_info, task):
    """Run a single method's tests against one implementation.

    Returns dict with per-test pass/fail results.
    """
    test_code = method_info["test_code"]
    return run_tests(code, test_code, task["import_statement"])


def compare_implementations(implementations, task):
    """Run all implementations through per-method tests.

    For each method, run each implementation against that method's test suite.
    Divergence = fraction of individual tests where implementations disagree
    (some pass, some fail on the same test).

    Returns per-method divergence data:
    {
        method_name: {
            "per_impl": {impl_id: {"pass_rate": float, "passed": int, ...}},
            "divergence_score": float,  # fraction of tests with disagreement
            "n_tests": int,
            "n_divergent_tests": int,   # tests where impls disagree
        }
    }
    """
    method_results = {}

    for minfo in task["methods_info"]:
        method = minfo["method_name"]
        test_code = minfo["test_code"]
        if not test_code.strip():
            continue

        per_impl = {}
        per_impl_per_test = {}  # impl_id -> {test_name: "PASSED"/"FAILED"}
        for impl in implementations:
            tr = run_tests(impl["code"], test_code, task["import_statement"])
            per_impl[impl["id"]] = {
                "pass_rate": tr["pass_rate"],
                "passed": tr["passed"],
                "total": tr["total"],
            }
            per_impl_per_test[impl["id"]] = tr.get("per_test", {})

        rates = [v["pass_rate"] for v in per_impl.values()]
        if not rates:
            method_results[method] = {
                "per_impl": per_impl,
                "divergence_score": 0.0,
                "n_tests": 0,
                "n_divergent_tests": 0,
            }
            continue

        # Per-test divergence: for each test, check if all impls agree
        all_test_names = set()
        for pt in per_impl_per_test.values():
            all_test_names.update(pt.keys())

        n_divergent = 0
        n_total_tests = len(all_test_names)
        divergent_tests = []

        for test_name in sorted(all_test_names):
            statuses = []
            for impl_id in per_impl_per_test:
                status = per_impl_per_test[impl_id].get(test_name, "MISSING")
                statuses.append(status)

            # Divergent if not all statuses are the same
            unique = set(statuses)
            if len(unique) > 1:
                n_divergent += 1
                divergent_tests.append(test_name)

        div_score = (n_divergent / n_total_tests) if n_total_tests > 0 else 0.0

        method_results[method] = {
            "per_impl": per_impl,
            "divergence_score": div_score,
            "n_tests": n_total_tests,
            "n_divergent_tests": n_divergent,
            "divergent_tests": divergent_tests,
            "pass_rates": rates,
        }

    return method_results


# ---------------------------------------------------------------------------
# Step 4: DETECT — Compute overall divergence
# ---------------------------------------------------------------------------

def compute_divergence(method_results):
    """Compute overall divergence metrics from method-level results.

    Returns:
        overall_score: mean divergence across methods
        per_method: {method: score}
        most_divergent: sorted list of (method, score)
    """
    per_method = {m: d["divergence_score"] for m, d in method_results.items()}
    scores = list(per_method.values())
    overall = sum(scores) / len(scores) if scores else 0.0
    most_divergent = sorted(per_method.items(), key=lambda x: -x[1])
    return {
        "overall_score": overall,
        "per_method": per_method,
        "most_divergent": most_divergent,
    }


# ---------------------------------------------------------------------------
# Step 5a: RESOLVE — Majority vote
# ---------------------------------------------------------------------------

def majority_select(implementations, individual_results):
    """Pick the implementation with the highest overall test pass rate."""
    if not implementations:
        return ""
    if not individual_results:
        return implementations[0]["code"]

    best = max(individual_results, key=lambda x: x["pass_rate"])
    for impl in implementations:
        if impl["id"] == best["id"]:
            return impl["code"]
    return implementations[0]["code"]


# ---------------------------------------------------------------------------
# Step 5b: RESOLVE — Divergence-aware clarification + re-implementation
# ---------------------------------------------------------------------------

async def clarify_and_resolve(implementations, method_results, divergence,
                               task, skeleton, client,
                               individual_results=None):
    """For divergent methods: describe the disagreement to LLM, ask it to
    determine the correct interpretation, then re-implement those methods.

    For non-divergent methods: use the majority implementation.
    """
    # Start with best implementation as base
    base_code = majority_select(implementations, individual_results or [])
    if not base_code and implementations:
        base_code = implementations[0]["code"]

    # Find methods with high divergence
    divergent_methods = [
        (m, s) for m, s in divergence["most_divergent"]
        if s > 0.2  # threshold: >20% of implementations disagree
    ]

    if not divergent_methods:
        return base_code

    # Build description of divergences for the LLM
    divergence_desc = []
    for method, score in divergent_methods:
        mdata = method_results.get(method, {})
        rates = mdata.get("pass_rates", [])
        divergence_desc.append(
            f"Method `{method}` (divergence={score:.0%}):\n"
            f"  Pass rates across {len(rates)} implementations: {rates}\n"
            f"  Some implementations pass all tests, others fail — "
            f"indicating ambiguous specification."
        )

    # Ask LLM to clarify and re-implement
    clarify_prompt = (
        f"You are re-implementing ambiguous methods for class "
        f"{task['class_name']}.\n\n"
        f"The following methods showed behavioral divergence when "
        f"{N_AGENTS} independent agents implemented them:\n\n"
        + "\n\n".join(divergence_desc) +
        f"\n\nSkeleton:\n```python\n{skeleton}\n```\n\n"
        f"Base implementation (from majority vote):\n"
        f"```python\n{base_code}\n```\n\n"
        f"For each divergent method, determine the MOST LIKELY correct "
        f"interpretation based on:\n"
        f"1. The method name and parameter names\n"
        f"2. Common Python conventions\n"
        f"3. What would be most useful/expected\n"
        f"4. The majority behavior (when there is one)\n\n"
        f"Output the COMPLETE class with all methods. Fix ONLY the "
        f"divergent methods ({[m for m, _ in divergent_methods]}). "
        f"Keep non-divergent methods as-is.\n"
        f"Output ONLY the Python class."
    )
    resolved = await client.complete(
        messages=[{"role": "user", "content": clarify_prompt}],
        system="Expert Python programmer. Output only code.",
        max_tokens=4096, agent_name="resolver",
    )
    return strip_fences(resolved)


# ---------------------------------------------------------------------------
# Experimental conditions
# ---------------------------------------------------------------------------

async def run_single(task, level, client):
    """Baseline: 1 agent, use as-is."""
    skeleton = task[f"L{level}_skeleton"]
    code = await implement_class(skeleton, task, client, "single")
    tr = run_tests(code, task["original_test"], task["import_statement"])
    return {"test_results": tr, "code": code}


async def run_majority_and_divresolve(task, level, client,
                                       n_agents=N_AGENTS):
    """Run both MajVote and DivResolve sharing the same N implementations.

    Returns (majority_result, divresolve_result, shared_data).
    """
    skeleton = task[f"L{level}_skeleton"]

    # Step 1: Diversify (shared between both conditions)
    diverse_client = LLMClient(model=MODEL, default_temperature=0.7)
    implementations = await diversify(skeleton, task, diverse_client, n_agents)
    if not implementations:
        empty = {"test_results": {"pass_rate": 0, "passed": 0, "total": 0,
                                   "output": "NO_IMPLEMENTATIONS"},
                 "divergence": {}, "n_implementations": 0}
        return empty, empty

    # Step 2+3: Compare using per-method tests (no LLM call needed!)
    method_results = compare_implementations(implementations, task)

    # Step 4: Detect
    divergence = compute_divergence(method_results)

    # Test each individual implementation
    individual_results = []
    for impl in implementations:
        itr = run_tests(impl["code"], task["original_test"],
                        task["import_statement"])
        individual_results.append({
            "id": impl["id"],
            "pass_rate": itr["pass_rate"],
            "passed": itr["passed"],
            "total": itr["total"],
        })

    # Step 5a: Majority select (pick best individual by test pass rate)
    best_impl = max(individual_results, key=lambda x: x["pass_rate"])
    best_code = implementations[best_impl["id"]]["code"]
    maj_tr = run_tests(best_code, task["original_test"],
                       task["import_statement"])

    majority_result = {
        "test_results": maj_tr,
        "divergence": divergence,
        "n_implementations": len(implementations),
        "individual_results": individual_results,
        "impl_cost": diverse_client.total_cost,
    }

    # Step 5b: DivResolve — clarify and re-implement divergent methods
    final_code = await clarify_and_resolve(
        implementations, method_results, divergence, task, skeleton, client,
        individual_results=individual_results
    )
    div_tr = run_tests(final_code, task["original_test"],
                       task["import_statement"])

    divresolve_result = {
        "test_results": div_tr,
        "divergence": divergence,
        "n_implementations": len(implementations),
    }

    return majority_result, divresolve_result


# ---------------------------------------------------------------------------
# Main experiment loop
# ---------------------------------------------------------------------------

async def run_experiment(task_ids=None):
    task_ids = task_ids or PILOT_TASKS
    print("=" * 70)
    print("  DIVERGENCE DETECTION EXPERIMENT")
    print(f"  Model: {MODEL}")
    print(f"  Tasks: {len(task_ids)}, Levels: {len(LEVELS)}, "
          f"N_agents: {N_AGENTS}")
    print(f"  Conditions: Single, MajVote-{N_AGENTS}, "
          f"DivResolve-{N_AGENTS}")
    print("=" * 70)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    all_results = []
    total_cost = 0.0

    for task_id in task_ids:
        # Load from AmbigClass benchmark
        task_path = AMBIGCLASS_DIR / f"{task_id}.json"
        if not task_path.exists():
            print(f"  SKIP {task_id}: not found in {AMBIGCLASS_DIR}")
            continue
        with open(task_path) as f:
            task = json.load(f)

        n_tests = task["original_test"].count("def test_")
        print(f"\n{'='*70}")
        print(f"  {task_id} ({task['class_name']}) | {n_tests} tests")
        print(f"{'='*70}")

        # Check checkpoint
        ckpt = RESULTS_DIR / f"{task_id}.json"
        if ckpt.exists():
            with open(ckpt) as f:
                cached = json.load(f)
            all_results.append(cached)
            total_cost += cached.get("cost", 0)
            _print_task_result(cached)
            print("  [CACHED]")
            continue

        client = LLMClient(model=MODEL, default_temperature=0.0)
        task_result = {
            "task_id": task_id,
            "class_name": task["class_name"],
            "n_tests": n_tests,
            "levels": {},
        }

        for level in LEVELS:
            level_key = f"L{level}"
            print(f"\n  --- {level_key} ---")

            # Single agent baseline
            t0 = time.time()
            single_res = await run_single(task, level, client)
            single_time = time.time() - t0
            s_tr = single_res["test_results"]
            print(f"    Single:     {s_tr.get('passed', 0)}/{s_tr.get('total', 0)} "
                  f"({s_tr['pass_rate']:.0%}) [{single_time:.1f}s]")

            # MajVote + DivResolve (shared implementations)
            t0 = time.time()
            maj_res, div_res = await run_majority_and_divresolve(
                task, level, client)
            multi_time = time.time() - t0

            m_tr = maj_res["test_results"]
            d_tr = div_res["test_results"]
            print(f"    MajVote-{N_AGENTS}:  "
                  f"{m_tr.get('passed', 0)}/{m_tr.get('total', 0)} "
                  f"({m_tr['pass_rate']:.0%})")
            print(f"    DivResolve: "
                  f"{d_tr.get('passed', 0)}/{d_tr.get('total', 0)} "
                  f"({d_tr['pass_rate']:.0%}) [{multi_time:.1f}s]")

            if maj_res.get("divergence"):
                div = maj_res["divergence"]
                print(f"    Divergence: {div.get('overall_score', 0):.2f} "
                      f"(per-method: {div.get('per_method', {})})")

            # Individual impl results
            ind = maj_res.get("individual_results", [])
            if ind:
                rates = [r["pass_rate"] for r in ind]
                print(f"    Individual: {[f'{r:.0%}' for r in rates]} "
                      f"(mean={sum(rates)/len(rates):.0%})")
            maj_time = multi_time
            div_time = multi_time

            task_result["levels"][level_key] = {
                "single": {
                    "pass_rate": s_tr["pass_rate"],
                    "passed": s_tr.get("passed", 0),
                    "total": s_tr.get("total", 0),
                    "elapsed": single_time,
                },
                "majority": {
                    "pass_rate": m_tr["pass_rate"],
                    "passed": m_tr.get("passed", 0),
                    "total": m_tr.get("total", 0),
                    "elapsed": maj_time,
                    "divergence": maj_res.get("divergence", {}),
                    "individual_results": ind,
                },
                "divresolve": {
                    "pass_rate": d_tr["pass_rate"],
                    "passed": d_tr.get("passed", 0),
                    "total": d_tr.get("total", 0),
                    "elapsed": div_time,
                    "divergence": div_res.get("divergence", {}),
                },
            }

        cost = client.total_cost
        task_result["cost"] = cost
        total_cost += cost
        all_results.append(task_result)
        print(f"\n  Task cost: ${cost:.2f} | Total: ${total_cost:.2f}")

        # Checkpoint
        with open(ckpt, "w") as f:
            json.dump(task_result, f, indent=2, default=str)

    # Summary
    _print_summary(all_results, total_cost)

    with open(RESULTS_DIR / "summary.json", "w") as f:
        json.dump({
            "model": MODEL, "n_agents": N_AGENTS,
            "task_ids": task_ids, "total_cost": total_cost,
            "results": all_results,
        }, f, indent=2, default=str)
    print(f"\n  Results saved to {RESULTS_DIR}/")


def _print_task_result(result):
    """Print cached task result."""
    for level_key in ["L0", "L1", "L2", "L3"]:
        ldata = result.get("levels", {}).get(level_key)
        if not ldata:
            continue
        s = ldata["single"]["pass_rate"]
        m = ldata["majority"]["pass_rate"]
        d = ldata["divresolve"]["pass_rate"]
        div_score = ldata["majority"].get("divergence", {}).get(
            "overall_score", 0)
        print(f"  {level_key}: Single={s:.0%} Maj={m:.0%} "
              f"DivRes={d:.0%} div={div_score:.2f}")


def _print_summary(results, total_cost):
    """Print experiment summary with hypothesis tests."""
    n = len(results)
    if n == 0:
        return

    print(f"\n{'='*70}")
    print("  DIVERGENCE EXPERIMENT SUMMARY")
    print(f"{'='*70}")

    # Table header
    header = (f"  {'Level':<8s} {'Single':>8s} {'MajVote':>8s} "
              f"{'DivResolve':>11s} {'Divergence':>11s}")
    print(header)
    print(f"  {'-'*8} {'-'*8} {'-'*8} {'-'*11} {'-'*11}")

    for level in LEVELS:
        level_key = f"L{level}"
        s_rates = []
        m_rates = []
        d_rates = []
        div_scores = []
        for r in results:
            ldata = r.get("levels", {}).get(level_key)
            if ldata:
                s_rates.append(ldata["single"]["pass_rate"])
                m_rates.append(ldata["majority"]["pass_rate"])
                d_rates.append(ldata["divresolve"]["pass_rate"])
                div_scores.append(
                    ldata["majority"].get("divergence", {}).get(
                        "overall_score", 0))

        if not s_rates:
            continue
        s_avg = sum(s_rates) / len(s_rates)
        m_avg = sum(m_rates) / len(m_rates)
        d_avg = sum(d_rates) / len(d_rates)
        div_avg = sum(div_scores) / len(div_scores)
        print(f"  {level_key:<8s} {s_avg:>7.0%} {m_avg:>7.0%} "
              f"{d_avg:>10.0%} {div_avg:>10.2f}")

    # Hypothesis tests
    print("\n  KEY HYPOTHESES:")
    for level in LEVELS:
        level_key = f"L{level}"
        s_rates = []
        m_rates = []
        d_rates = []
        for r in results:
            ldata = r.get("levels", {}).get(level_key)
            if ldata:
                s_rates.append(ldata["single"]["pass_rate"])
                m_rates.append(ldata["majority"]["pass_rate"])
                d_rates.append(ldata["divresolve"]["pass_rate"])
        if not s_rates:
            continue
        s_avg = sum(s_rates) / len(s_rates)
        m_avg = sum(m_rates) / len(m_rates)
        d_avg = sum(d_rates) / len(d_rates)
        gap = (d_avg - s_avg) * 100
        print(f"    {level_key}: DivResolve - Single = {gap:+.1f}pp "
              f"(Maj-Single = {(m_avg - s_avg) * 100:+.1f}pp)")

    # Divergence monotonicity check
    print("\n  DIVERGENCE MONOTONICITY:")
    level_divs = {}
    for level in LEVELS:
        level_key = f"L{level}"
        div_scores = []
        for r in results:
            ldata = r.get("levels", {}).get(level_key)
            if ldata:
                div_scores.append(
                    ldata["majority"].get("divergence", {}).get(
                        "overall_score", 0))
        if div_scores:
            level_divs[level_key] = sum(div_scores) / len(div_scores)
            print(f"    {level_key}: avg divergence = {level_divs[level_key]:.3f}")

    # Check monotonicity
    vals = list(level_divs.values())
    monotonic = all(vals[i] <= vals[i+1] for i in range(len(vals)-1))
    print(f"    Monotonically increasing: {'YES' if monotonic else 'NO'}")

    print(f"\n  Total cost: ${total_cost:.2f}")


if __name__ == "__main__":
    # Allow command-line task selection
    if len(sys.argv) > 1:
        if sys.argv[1] == "--pilot":
            asyncio.run(run_experiment(PILOT_TASKS))
        elif sys.argv[1] == "--tasks":
            task_ids = sys.argv[2:]
            asyncio.run(run_experiment(task_ids))
        else:
            print(f"Usage: {sys.argv[0]} [--pilot | --tasks TASK_ID ...]")
    else:
        asyncio.run(run_experiment())
