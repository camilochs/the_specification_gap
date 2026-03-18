"""Build AmbigClass benchmark: ClassEval with 4 levels of controlled spec degradation.

Levels:
  L0: Full — original ClassEval skeleton (no change)
  L1: No examples — remove doctest >>> lines
  L2: Vague — LLM-assisted removal of edge cases, merge behavior, exact algorithms
  L3: Minimal — remove all docstrings (signatures + constructor only)

Reads: data/classeval/classeval_data.json
Saves: data/ambigclass/{task_id}.json  (one file per task, all 4 skeleton variants)
"""

import asyncio
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from src.llm.client import LLMClient  # noqa: E402

MODEL = "claude-sonnet-4-20250514"
CLASSEVAL_DATA = Path("data/classeval/classeval_data.json")
OUTPUT_DIR = Path("data/ambigclass")


# ---------------------------------------------------------------------------
# Stripping functions (L1 and L3 reuse from ambiguity_pilot)
# ---------------------------------------------------------------------------

def strip_level_1(skeleton):
    """L1: Remove doctest examples (>>> lines) but keep descriptions."""
    lines = skeleton.split("\n")
    out = []
    in_doctest = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith(">>>") or (
            in_doctest and stripped and not stripped.startswith('"""')
        ):
            in_doctest = True
            continue
        if in_doctest and (stripped.startswith('"""') or stripped == ""):
            in_doctest = False
            if stripped.startswith('"""'):
                out.append(line)
            continue
        in_doctest = False
        out.append(line)
    return "\n".join(out)


def strip_level_3(skeleton):
    """L3: Remove all docstrings — keep only signatures + constructor body."""
    lines = skeleton.split("\n")
    out = []
    in_docstring = False
    for line in lines:
        stripped = line.strip()
        if not in_docstring and stripped.startswith('"""'):
            in_docstring = True
            if stripped.endswith('"""') and len(stripped) > 3:
                in_docstring = False
                continue
            continue
        if in_docstring:
            if stripped.endswith('"""'):
                in_docstring = False
            continue
        out.append(line)
    return "\n".join(out)


# ---------------------------------------------------------------------------
# L2: LLM-assisted vague docstrings
# ---------------------------------------------------------------------------

async def generate_l2_skeleton(task, client):
    """Use LLM to create a vague version of the skeleton.

    Keeps: method purpose, parameter names/types, return type.
    Removes: edge cases, merge/update behavior, exact algorithms,
             return format details, doctest examples.
    """
    prompt = (
        f"Rewrite this class skeleton's docstrings to be VAGUE.\n\n"
        f"```python\n{task['skeleton']}\n```\n\n"
        f"Rules:\n"
        f"1. Keep each method's ONE-LINE purpose (e.g., 'Add stock to portfolio')\n"
        f"2. Keep parameter names and basic types if mentioned\n"
        f"3. Keep return type if mentioned (e.g., 'Returns None')\n"
        f"4. REMOVE all of these:\n"
        f"   - Doctest examples (>>> lines)\n"
        f"   - Edge case behavior (what happens with duplicates, empty input, etc.)\n"
        f"   - Merge/update/accumulation logic\n"
        f"   - Exact algorithms or step-by-step procedures\n"
        f"   - Return format details (exact dict structure, string format, etc.)\n"
        f"   - Specific numeric thresholds or boundary conditions\n"
        f"5. Keep the class docstring as-is (first docstring)\n"
        f"6. Keep ALL method signatures exactly as-is\n"
        f"7. Keep the constructor (__init__) body exactly as-is\n"
        f"8. All non-init method bodies should be just `pass`\n\n"
        f"Output ONLY the complete Python class skeleton."
    )
    raw = await client.complete(
        messages=[{"role": "user", "content": prompt}],
        system=(
            "You simplify code documentation. Preserve structure exactly. "
            "Output only the Python class."
        ),
        max_tokens=4096, agent_name="l2_stripper",
    )
    # Clean fences
    raw = raw.strip()
    if raw.startswith("```python"):
        raw = raw[len("```python"):]
    elif raw.startswith("```"):
        raw = raw[3:]
    if raw.endswith("```"):
        raw = raw[:-3]
    return raw.strip()


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def validate_l0(original, l0):
    """L0 should be identical to original."""
    return original == l0


def validate_l1(l1):
    """L1 should have no >>> lines."""
    for line in l1.split("\n"):
        if line.strip().startswith(">>>"):
            return False
    return True


def validate_l3(l3):
    """L3 should have no docstrings."""
    return '"""' not in l3


def validate_l2(l2, l0):
    """L2 should have docstrings (not L3) but fewer details than L0."""
    has_docstrings = '"""' in l2
    shorter = len(l2) < len(l0)
    return has_docstrings and shorter


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

async def build_benchmark():
    print("=" * 70)
    print("  BUILD AMBIGCLASS BENCHMARK")
    print(f"  Model (for L2): {MODEL}")
    print("=" * 70)

    with open(CLASSEVAL_DATA) as f:
        all_tasks = json.load(f)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    client = LLMClient(model=MODEL, default_temperature=0.0)
    stats = {"total": 0, "l2_generated": 0, "l2_cached": 0, "errors": []}

    for i, task in enumerate(all_tasks):
        task_id = task["task_id"]
        out_path = OUTPUT_DIR / f"{task_id}.json"

        # Check cache
        if out_path.exists():
            with open(out_path) as f:
                existing = json.load(f)
            if all(f"L{lvl}_skeleton" in existing for lvl in range(4)):
                stats["total"] += 1
                stats["l2_cached"] += 1
                print(f"  [{i+1:3d}/{len(all_tasks)}] {task_id} — cached")
                continue

        skeleton = task["skeleton"]
        l0 = skeleton
        l1 = strip_level_1(skeleton)
        l3 = strip_level_3(skeleton)

        # L2: LLM-assisted
        try:
            l2 = await generate_l2_skeleton(task, client)
            stats["l2_generated"] += 1
        except Exception as e:
            print(f"  WARNING: L2 generation failed for {task_id}: {e}")
            # Fallback: use L1 as L2 (slightly less degraded than intended)
            l2 = l1
            stats["errors"].append(task_id)

        # Validate
        v0 = validate_l0(skeleton, l0)
        v1 = validate_l1(l1)
        v2 = validate_l2(l2, l0)
        v3 = validate_l3(l3)

        result = {
            "task_id": task_id,
            "class_name": task["class_name"],
            "L0_skeleton": l0,
            "L1_skeleton": l1,
            "L2_skeleton": l2,
            "L3_skeleton": l3,
            "validation": {
                "L0_exact_match": v0,
                "L1_no_examples": v1,
                "L2_vague": v2,
                "L3_no_docstrings": v3,
            },
            "original_test": task["test"],
            "import_statement": task["import_statement"],
            "class_constructor": task["class_constructor"],
            "methods_info": task["methods_info"],
        }

        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)

        vstr = ("OK" if all([v0, v1, v2, v3])
                else f"WARN: L0={v0} L1={v1} L2={v2} L3={v3}")
        print(f"  [{i+1:3d}/{len(all_tasks)}] {task_id} "
              f"({task['class_name']}) — {vstr}")
        stats["total"] += 1

    # Summary
    print(f"\n{'='*70}")
    print(f"  DONE: {stats['total']} tasks processed")
    print(f"  L2 generated: {stats['l2_generated']}, cached: {stats['l2_cached']}")
    if stats["errors"]:
        print(f"  Errors (used L1 fallback): {stats['errors']}")
    print(f"  Cost: ${client.total_cost:.2f}")
    print(f"  Output: {OUTPUT_DIR}/")
    print(f"{'='*70}")

    # Save manifest
    manifest = {
        "model": MODEL,
        "total_tasks": stats["total"],
        "levels": {
            "L0": "Full — original ClassEval skeleton",
            "L1": "No examples — doctest >>> lines removed",
            "L2": "Vague — LLM-simplified docstrings (edge cases, algorithms removed)",
            "L3": "Minimal — all docstrings removed",
        },
        "cost": client.total_cost,
        "errors": stats["errors"],
    }
    with open(OUTPUT_DIR / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)


if __name__ == "__main__":
    asyncio.run(build_benchmark())
