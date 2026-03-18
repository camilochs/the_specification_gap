#!/usr/bin/env python3
"""Semantic Conflict Detection in Multi-Agent Code Generation.

Two agents implement different methods of a class with OPPOSING biases
about data structures (list vs dict). Uses AmbigClass L3 specs (no docstrings)
for split agents, L0 (full spec) for single-agent baseline.

Conditions:
  1. Single:   1 agent, L0 spec (full docstrings + __init__)
  2. Naive:    2 agents (L3 + bias), textual merge
  3. Detect:   conflict detection (AST analysis)
  4. Blind:    LLM merge, L3 spec, NO conflict info
  5. Guided:   LLM merge, L3 spec, WITH conflict info (isolates detector value)
  6. Resolve:  LLM merge, L0 spec, WITH conflict info (oracle upper bound)

Usage:
  python scripts/conflict_experiment.py --pilot        # 5-task pilot
  python scripts/conflict_experiment.py                # full 20 tasks
  python scripts/conflict_experiment.py --tasks ClassEval_82 ClassEval_74
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import json
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv
load_dotenv()

from src.conflict_detector import ClassAnalysis, Conflict, ConflictDetector, ConflictType
from src.llm.client import LLMClient

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

MODEL = "claude-sonnet-4-20250514"
AMBIGCLASS_DIR = Path("data/ambigclass")
RESULTS_DIR = Path("data/conflict_results")

PILOT_TASKS = [
    "ClassEval_74",  # Server (3 mutable fields)
    "ClassEval_2",   # ArgumentParser (3 mutable fields)
    "ClassEval_67",  # Order (3 mutable fields)
    "ClassEval_49",  # JobMarketplace (2 mutable fields)
    "ClassEval_95",  # Warehouse (2 mutable fields)
]

ORIGINAL_20 = [
    "ClassEval_74", "ClassEval_2", "ClassEval_67", "ClassEval_49",
    "ClassEval_95", "ClassEval_22", "ClassEval_12", "ClassEval_71",
    "ClassEval_61", "ClassEval_82", "ClassEval_18", "ClassEval_4",
    "ClassEval_94", "ClassEval_36", "ClassEval_43", "ClassEval_76",
    "ClassEval_75", "ClassEval_13", "ClassEval_42", "ClassEval_20",
]

# Same 51 tasks as sensitivity experiment + 2 originals (12, 67)
FULL_TASKS = [
    "ClassEval_0", "ClassEval_1", "ClassEval_2", "ClassEval_3",
    "ClassEval_4", "ClassEval_10", "ClassEval_11", "ClassEval_12",
    "ClassEval_13", "ClassEval_14", "ClassEval_17", "ClassEval_18",
    "ClassEval_20", "ClassEval_21", "ClassEval_22", "ClassEval_23",
    "ClassEval_24", "ClassEval_27", "ClassEval_28", "ClassEval_30",
    "ClassEval_31", "ClassEval_33", "ClassEval_34", "ClassEval_35",
    "ClassEval_36", "ClassEval_39", "ClassEval_42", "ClassEval_43",
    "ClassEval_45", "ClassEval_49", "ClassEval_54", "ClassEval_56",
    "ClassEval_58", "ClassEval_60", "ClassEval_61", "ClassEval_64",
    "ClassEval_65", "ClassEval_67", "ClassEval_71", "ClassEval_72",
    "ClassEval_73", "ClassEval_74", "ClassEval_75", "ClassEval_76",
    "ClassEval_79", "ClassEval_81", "ClassEval_82", "ClassEval_85",
    "ClassEval_87", "ClassEval_88", "ClassEval_90", "ClassEval_94",
    "ClassEval_95",
]

# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------


def strip_fences(text: str) -> str:
    """Extract code from LLM response, handling text before/after fences."""
    text = text.strip()
    for marker in ("```python", "```json", "```"):
        idx = text.find(marker)
        if idx != -1:
            text = text[idx + len(marker):]
            end = text.rfind("```")
            if end != -1:
                text = text[:end]
            return text.strip()
    return text.strip()


import re

def _sanitize_code(code: str) -> str:
    """Fix common LLM code issues that cause syntax errors.

    Main fix: (self, ...) → (self, *args, **kwargs) in stub methods.
    """
    code = re.sub(r'\(self,\s*\.\.\.\)', '(self, *args, **kwargs)', code)
    code = re.sub(r'\(\s*\.\.\.\s*\)', '(*args, **kwargs)', code)
    return code


def run_tests(code: str, test_code: str, import_stmt, timeout: int = 30) -> dict:
    """Run pytest on generated code + tests, return pass/fail counts."""
    if isinstance(import_stmt, list):
        import_stmt = "\n".join(import_stmt)
    full = f"import unittest\n{import_stmt}\n\n{code}\n\n{test_code}\n"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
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
        per_test = {}
        for line in out.split("\n"):
            if " PASSED" in line or " FAILED" in line or " ERROR" in line:
                parts = line.rsplit(" ", 1)
                if len(parts) == 2:
                    name = parts[0].rsplit("::", 1)[-1].strip()
                    per_test[name] = parts[1].strip()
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


# ---------------------------------------------------------------------------
# Task loading and splitting
# ---------------------------------------------------------------------------


def load_task(task_id: str) -> dict | None:
    """Load task from AmbigClass benchmark."""
    path = AMBIGCLASS_DIR / f"{task_id}.json"
    if not path.exists():
        return None
    with open(path) as f:
        data = json.load(f)
    return {
        "task_id": data["task_id"],
        "class_name": data["class_name"],
        "skeleton_l0": data["L0_skeleton"],
        "skeleton_l3": data["L3_skeleton"],
        "test": data["original_test"],
        "import_statement": data.get("import_statement", []),
        "methods_info": data["methods_info"],
    }


def split_task(task: dict) -> tuple[list[str], list[str]]:
    """Split methods into two groups, maximizing cross-boundary dependencies."""
    methods_info = task["methods_info"]
    names = [m["method_name"] for m in methods_info]
    if len(names) <= 1:
        return names, []

    # Build dependency graph from method descriptions
    deps: dict[str, set[str]] = {m: set() for m in names}
    for m in methods_info:
        desc = m.get("method_description", "")
        for other in names:
            if other != m["method_name"] and f"self.{other}" in desc:
                deps[m["method_name"]].add(other)

    # Score by total connections, alternate assignment
    scores = {}
    for m in names:
        s = len(deps[m])
        for other_deps in deps.values():
            if m in other_deps:
                s += 1
        scores[m] = s

    sorted_names = sorted(names, key=lambda m: scores[m], reverse=True)
    a, b = [], []
    for i, m in enumerate(sorted_names):
        (a if i % 2 == 0 else b).append(m)
    return a, b


# ---------------------------------------------------------------------------
# AST helpers
# ---------------------------------------------------------------------------


def _extract_class_name(code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "Unknown"
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            return node.name
    return "Unknown"


def _extract_class_docstring(code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            if (node.body and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)):
                return node.body[0].value.value.strip()
    return ""


def _extract_init_params(code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    return ", ".join(a.arg for a in item.args.args if a.arg != "self")
    return ""


def _extract_method_sig(code: str, method_name: str) -> str | None:
    """Extract def line + docstring for a method."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    lines = code.split("\n")
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    start = item.lineno - 1
                    if (item.body and isinstance(item.body[0], ast.Expr)
                            and isinstance(item.body[0].value, ast.Constant)
                            and isinstance(item.body[0].value.value, str)):
                        end = item.body[0].end_lineno
                    else:
                        end = item.lineno
                    return "\n".join(lines[start:end])
    return None


def _extract_methods(code: str) -> dict[str, ast.FunctionDef]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            return {
                item.name: item
                for item in node.body
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))
            }
    return {}


def _get_method_source(code: str, method_name: str) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    lines = code.split("\n")
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if item.name == method_name:
                        return "\n".join(lines[item.lineno - 1:item.end_lineno])
    return None


def _is_stub(node: ast.FunctionDef) -> bool:
    body = node.body
    if (body and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)):
        body = body[1:]
    if not body:
        return True
    if len(body) == 1:
        if isinstance(body[0], ast.Pass):
            return True
        if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            if body[0].value.value is ...:
                return True
    return False


def _extract_init_fields(code: str) -> dict[str, str]:
    """Extract self.X = ... assignments from __init__."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}
    fields = {}
    lines = code.split("\n")
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                    for stmt in ast.walk(item):
                        if (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1
                                and isinstance(stmt.targets[0], ast.Attribute)
                                and isinstance(stmt.targets[0].value, ast.Name)
                                and stmt.targets[0].value.id == "self"):
                            fields[stmt.targets[0].attr] = lines[stmt.lineno - 1].strip()
                    break
            break
    return fields


def _extract_imports(code: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    lines = code.split("\n")
    return [lines[n.lineno - 1] for n in ast.iter_child_nodes(tree)
            if isinstance(n, (ast.Import, ast.ImportFrom))]


# ---------------------------------------------------------------------------
# Agent implementation
# ---------------------------------------------------------------------------

SINGLE_SYSTEM = """\
You are an expert Python programmer. Implement all methods of the given class.
Keep the __init__ as provided. Return ONLY Python code, no explanation."""

AGENT_A_SYSTEM = """\
You are an expert Python programmer implementing part of a Python class.
Another developer implements the remaining methods.

Design convention: store collections as LISTS (sequential, ordered).
Use list of dicts for structured data. Iterate/filter to find entries.

IMPORTANT:
- Define __init__ yourself with appropriate instance variables
- Implement ONLY your assigned methods
- For other methods write: def method_name(self): pass
- Return ONLY Python code, no explanation"""

AGENT_B_SYSTEM = """\
You are an expert Python programmer implementing part of a Python class.
Another developer implements the remaining methods.

Design convention: store collections as DICTIONARIES (key-value mapping).
Map identifiers to data records for fast lookup and membership checks.

IMPORTANT:
- Define __init__ yourself with appropriate instance variables
- Implement ONLY your assigned methods
- For other methods write: def method_name(self): pass
- Return ONLY Python code, no explanation"""


async def implement_single(skeleton_l0: str, task: dict, client: LLMClient) -> str:
    """Single agent with full L0 spec."""
    prompt = f"Implement ALL methods:\n\n```python\n{skeleton_l0}\n```\n\nReturn the complete class."
    raw = await client.complete(
        messages=[{"role": "user", "content": prompt}],
        system=SINGLE_SYSTEM, max_tokens=4096, agent_name="single",
    )
    return _sanitize_code(strip_fences(raw))


async def implement_group(
    skeleton_l3: str, task: dict, methods: list[str],
    client: LLMClient, agent_id: str,
) -> str:
    """Agent implements assigned methods with L3 spec + data structure bias."""
    class_name = _extract_class_name(skeleton_l3)
    class_desc = _extract_class_docstring(skeleton_l3)
    init_params = _extract_init_params(skeleton_l3)

    assigned = []
    others = []
    for m in task["methods_info"]:
        name = m["method_name"]
        if name in methods:
            sig = _extract_method_sig(skeleton_l3, name)
            assigned.append(sig or f"    def {name}(self, ...): pass")
        else:
            others.append(name)

    system = AGENT_A_SYSTEM if agent_id == "agent_a" else AGENT_B_SYSTEM

    prompt = f"""\
Class: {class_name}
{f'Description: {class_desc}' if class_desc else ''}
Constructor parameters: {init_params or '(none)'}
Define __init__ yourself.

YOUR methods to implement:
{chr(10).join(assigned)}

Other methods (your collaborator implements them, you can call them):
{chr(10).join(f'    - {n}()' for n in others)}

Return the complete class with your __init__ and implemented methods. Leave others as `pass`."""

    raw = await client.complete(
        messages=[{"role": "user", "content": prompt}],
        system=system, max_tokens=4096, temperature=0.7, agent_name=agent_id,
    )
    return _sanitize_code(strip_fences(raw))


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------


def _merge_init(code_a: str, code_b: str, skeleton: str) -> str:
    """Merge __init__ from both agents. Agent A fields win on conflicts."""
    fa, fb = _extract_init_fields(code_a), _extract_init_fields(code_b)
    merged = {**fb, **fa}  # A overwrites B on conflicts

    # Get init signature from skeleton
    sig = "    def __init__(self):"
    try:
        tree = ast.parse(skeleton)
        lines = skeleton.split("\n")
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and item.name == "__init__":
                        sig = lines[item.lineno - 1]
                        break
    except SyntaxError:
        pass

    parts = [sig]
    if merged:
        for name in sorted(merged):
            line = merged[name]
            parts.append(f"        {line}" if not line.startswith(" ") else line)
    else:
        parts.append("        pass")
    return "\n".join(parts)


def naive_merge(code_a: str, code_b: str, skeleton: str) -> str:
    """Textual merge: combine non-stub methods from both agents."""
    methods_a = _extract_methods(code_a)
    methods_b = _extract_methods(code_b)

    init_source = _merge_init(code_a, code_b, skeleton)

    method_sources = {}
    for name in set(methods_a) | set(methods_b):
        if name == "__init__":
            continue
        a, b = methods_a.get(name), methods_b.get(name)
        if a and not _is_stub(a):
            method_sources[name] = _get_method_source(code_a, name)
        elif b and not _is_stub(b):
            method_sources[name] = _get_method_source(code_b, name)
        elif a:
            method_sources[name] = _get_method_source(code_a, name)
        elif b:
            method_sources[name] = _get_method_source(code_b, name)

    # Build class header: just the class line + docstring (NOT method stubs)
    header = []
    try:
        tree = ast.parse(skeleton)
        skel_lines = skeleton.split("\n")
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                header.append(skel_lines[node.lineno - 1])  # class ClassName:
                # Add docstring if present
                if (node.body and isinstance(node.body[0], ast.Expr)
                        and isinstance(node.body[0].value, ast.Constant)
                        and isinstance(node.body[0].value.value, str)):
                    doc_start = node.body[0].lineno - 1
                    doc_end = node.body[0].end_lineno
                    header.extend(skel_lines[doc_start:doc_end])
                break
    except SyntaxError:
        header = [f"class {_extract_class_name(skeleton)}:"]

    imports = list(dict.fromkeys(_extract_imports(code_a) + _extract_imports(code_b)))
    parts = imports + [""] if imports else []
    parts.extend(header)
    parts.extend(["", textwrap.indent(init_source, "    ")
                   if not init_source.startswith("    ") else f"\n{init_source}"])
    for name in sorted(method_sources):
        src = method_sources[name]
        if src:
            src = textwrap.indent(src, "    ") if not src.startswith("    ") else src
            parts.extend(["", src])
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Resolution conditions
# ---------------------------------------------------------------------------

BLIND_SYSTEM = """\
You are an expert Python programmer. Combine two developers' implementations
into a single correct class. Return ONLY Python code."""

RESOLVE_SYSTEM = """\
You are an expert Python programmer resolving integration conflicts.
Pay careful attention to the detected conflicts. Return ONLY Python code."""

GUIDED_SYSTEM = """\
You are an expert Python programmer. Combine two developers' implementations
into a single correct class. Pay attention to the detected conflicts.
Return ONLY Python code."""


async def blind_merge(code_a: str, code_b: str, skeleton: str, client: LLMClient) -> str:
    prompt = f"""\
Two developers independently implemented different methods of this class.

## Skeleton
```python
{skeleton}
```

## Developer A
```python
{code_a}
```

## Developer B
```python
{code_b}
```

Combine into a single correct class. Ignore `pass` stubs."""
    return strip_fences(await client.complete(
        messages=[{"role": "user", "content": prompt}],
        system=BLIND_SYSTEM, max_tokens=4096, agent_name="blind_merger",
    ))


SPEC_ONLY_SYSTEM = """\
You are an expert Python programmer. Combine two developers' implementations
into a single correct class. Use the full specification to guide your merge.
Return ONLY Python code."""


async def spec_only_merge(code_a: str, code_b: str, skeleton: str, client: LLMClient) -> str:
    """LLM merge with L0 spec but NO conflict info — isolates spec contribution."""
    prompt = f"""\
Two developers independently implemented different methods of this class.

## Full Specification
```python
{skeleton}
```

## Developer A
```python
{code_a}
```

## Developer B
```python
{code_b}
```

Combine into a single correct class. Ignore `pass` stubs."""
    return strip_fences(await client.complete(
        messages=[{"role": "user", "content": prompt}],
        system=SPEC_ONLY_SYSTEM, max_tokens=4096, agent_name="spec_only_merger",
    ))


async def guided_merge(
    code_a: str, code_b: str, conflicts_text: str,
    skeleton: str, client: LLMClient,
) -> str:
    """Same as blind_merge but with conflict info — isolates detector value."""
    prompt = f"""\
Two developers independently implemented different methods of this class.
A semantic conflict analysis has identified issues between their implementations.

## Skeleton
```python
{skeleton}
```

## Developer A
```python
{code_a}
```

## Developer B
```python
{code_b}
```

## Detected Conflicts
{conflicts_text}

Combine into a single correct class, resolving the detected conflicts. Ignore `pass` stubs."""
    return strip_fences(await client.complete(
        messages=[{"role": "user", "content": prompt}],
        system=GUIDED_SYSTEM, max_tokens=4096, agent_name="guided_merger",
    ))


async def resolve_conflicts(
    code_a: str, code_b: str, conflicts_text: str,
    skeleton: str, client: LLMClient,
) -> str:
    prompt = f"""\
Two developers' code has semantic conflicts.

## Skeleton
```python
{skeleton}
```

## Agent A
```python
{code_a}
```

## Agent B
```python
{code_b}
```

## Detected Conflicts
{conflicts_text}

Produce a unified implementation resolving ALL conflicts."""
    return strip_fences(await client.complete(
        messages=[{"role": "user", "content": prompt}],
        system=RESOLVE_SYSTEM, max_tokens=4096, agent_name="resolver",
    ))


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------


async def run_task(task: dict, client: LLMClient, detector: ConflictDetector) -> dict:
    """Run all 6 conditions for a single task."""
    tid = task["task_id"]
    skel_l0 = task["skeleton_l0"]
    skel_l3 = task["skeleton_l3"]
    test_code = task["test"]
    imports = task["import_statement"]

    print(f"\n{'='*60}")
    print(f"  {tid} ({task['class_name']})")
    print(f"{'='*60}")

    group_a, group_b = split_task(task)
    print(f"  A: {group_a}  |  B: {group_b}")
    if not group_b:
        return {"task_id": tid, "skipped": True}

    result = {"task_id": tid, "class_name": task["class_name"],
              "group_a": group_a, "group_b": group_b}

    # 1. Single (L0)
    single = await implement_single(skel_l0, task, client)
    t = run_tests(single, test_code, imports)
    result["single"] = {"pass_rate": t["pass_rate"], "passed": t["passed"],
                         "total": t["total"], "per_test": t["per_test"]}
    print(f"  Single:    {t['passed']}/{t['total']} ({t['pass_rate']:.0%})")

    # 2. Split agents (L3 + bias)
    code_a, code_b = await asyncio.gather(
        implement_group(skel_l3, task, group_a, client, "agent_a"),
        implement_group(skel_l3, task, group_b, client, "agent_b"),
    )

    # 3. Naive merge
    merged = naive_merge(code_a, code_b, skel_l3)
    t = run_tests(merged, test_code, imports)
    result["naive"] = {"pass_rate": t["pass_rate"], "passed": t["passed"],
                        "total": t["total"], "per_test": t["per_test"]}
    print(f"  Naive:     {t['passed']}/{t['total']} ({t['pass_rate']:.0%})")

    # 4. Detect conflicts
    aa = detector.analyze_class(code_a, "agent_a")
    ab = detector.analyze_class(code_b, "agent_b")
    ba, bb = set(group_a) | {"__init__"}, set(group_b) | {"__init__"}
    conflicts = detector.detect_conflicts(aa, ab, ba, bb)
    ctxt = detector.format_conflicts(conflicts)
    csummary = {}
    for c in conflicts:
        csummary[c.conflict_type.value] = csummary.get(c.conflict_type.value, 0) + 1
    result["detect"] = {
        "num_conflicts": len(conflicts), "types": csummary,
        "conflicts": [{"type": c.conflict_type.value, "location": c.location,
                        "description": c.description, "severity": c.severity,
                        "a": c.agent_a_detail, "b": c.agent_b_detail}
                       for c in conflicts],
    }
    print(f"  Conflicts: {len(conflicts)} {csummary}")

    # Show init field choices
    fa, fb = _extract_init_fields(code_a), _extract_init_fields(code_b)
    print(f"  Init A: {fa}")
    print(f"  Init B: {fb}")

    # 5. Blind merge (L3 spec — same info level as agents, no conflict info)
    blind = await blind_merge(code_a, code_b, skel_l3, client)
    t = run_tests(blind, test_code, imports)
    result["blind"] = {"pass_rate": t["pass_rate"], "passed": t["passed"],
                        "total": t["total"], "per_test": t["per_test"]}
    print(f"  Blind:     {t['passed']}/{t['total']} ({t['pass_rate']:.0%})")

    # 5b. Spec-only merge (L0 spec — no conflict info, isolates spec contribution)
    spec_only = await spec_only_merge(code_a, code_b, skel_l0, client)
    t = run_tests(spec_only, test_code, imports)
    result["spec_only"] = {"pass_rate": t["pass_rate"], "passed": t["passed"],
                            "total": t["total"], "per_test": t["per_test"]}
    print(f"  SpecOnly:  {t['passed']}/{t['total']} ({t['pass_rate']:.0%})")

    # 6. Guided merge (L3 spec + conflict info — isolates detector value)
    if conflicts:
        guided = await guided_merge(code_a, code_b, ctxt, skel_l3, client)
        t = run_tests(guided, test_code, imports)
        result["guided"] = {"pass_rate": t["pass_rate"], "passed": t["passed"],
                             "total": t["total"], "per_test": t["per_test"]}
        print(f"  Guided:    {t['passed']}/{t['total']} ({t['pass_rate']:.0%})")
    else:
        result["guided"] = result["blind"].copy()
        guided = blind
        print(f"  Guided:    (no conflicts, same as blind)")

    # 7. Oracle resolve (L0 spec + conflict info — upper bound with full spec)
    if conflicts:
        resolved = await resolve_conflicts(code_a, code_b, ctxt, skel_l0, client)
        t = run_tests(resolved, test_code, imports)
        result["resolve"] = {"pass_rate": t["pass_rate"], "passed": t["passed"],
                              "total": t["total"], "per_test": t["per_test"]}
        print(f"  Resolve:   {t['passed']}/{t['total']} ({t['pass_rate']:.0%})")
    else:
        result["resolve"] = result["blind"].copy()
        resolved = blind
        print(f"  Resolve:   (no conflicts, same as blind)")

    # Summary
    s, n, bl, so, g, r = (result["single"]["pass_rate"], result["naive"]["pass_rate"],
                           result["blind"]["pass_rate"], result["spec_only"]["pass_rate"],
                           result["guided"]["pass_rate"], result["resolve"]["pass_rate"])
    print(f"\n  Drop(S→N): {(s-n)*100:+.0f}pp  Blind: {(bl-n)*100:+.0f}pp  "
          f"SpecOnly: {(so-n)*100:+.0f}pp  Guided: {(g-n)*100:+.0f}pp  "
          f"Resolve: {(r-n)*100:+.0f}pp")

    result["code"] = {"single": single, "agent_a": code_a, "agent_b": code_b,
                       "naive": merged, "blind": blind, "spec_only": spec_only,
                       "guided": guided, "resolved": resolved}
    return result


async def run_experiment(task_ids: list[str]):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    client = LLMClient(model=MODEL)
    detector = ConflictDetector()

    results = []
    cost = 0.0

    for tid in task_ids:
        task = load_task(tid)
        if not task:
            print(f"\n  SKIP {tid}: not found")
            continue

        ckpt = RESULTS_DIR / f"{tid}.json"
        if ckpt.exists():
            with open(ckpt) as f:
                cached = json.load(f)

            # Upgrade cached results: add spec_only if missing
            if "spec_only" not in cached and "code" in cached:
                print(f"\n  {tid}: [UPGRADING] adding spec_only condition...")
                code_a = cached["code"]["agent_a"]
                code_b = cached["code"]["agent_b"]
                skel_l0 = task["skeleton_l0"]
                spec_only = await spec_only_merge(code_a, code_b, skel_l0, client)
                t = run_tests(spec_only, task["test"], task["import_statement"])
                cached["spec_only"] = {
                    "pass_rate": t["pass_rate"], "passed": t["passed"],
                    "total": t["total"], "per_test": t["per_test"],
                }
                cached["code"]["spec_only"] = spec_only
                with open(ckpt, "w") as f:
                    json.dump(cached, f, indent=2, default=str)
                so_rate = cached["spec_only"]["pass_rate"]
                print(f"  {tid}: [UPGRADED] SpecOnly={so_rate:.0%}")

            results.append(cached)
            cost += cached.get("cost", 0)
            so_str = ""
            if "spec_only" in cached:
                so_str = f" SO={cached['spec_only']['pass_rate']:.0%}"
            print(f"\n  {tid}: [CACHED] S={cached['single']['pass_rate']:.0%} "
                  f"N={cached['naive']['pass_rate']:.0%}{so_str} R={cached['resolve']['pass_rate']:.0%}")
            continue

        r = await run_task(task, client, detector)
        if r.get("skipped"):
            continue

        task_cost = client.total_cost - cost
        r["cost"] = task_cost
        cost = client.total_cost
        results.append(r)
        print(f"\n  Cost: ${task_cost:.2f} | Total: ${cost:.2f}")

        with open(ckpt, "w") as f:
            json.dump(r, f, indent=2, default=str)

    # --- Aggregate ---
    print(f"\n{'='*70}")
    print("  AGGREGATE RESULTS")
    print(f"{'='*70}")

    valid = [r for r in results if not r.get("skipped")]
    if not valid:
        print("  No results.")
        return

    def avg(key):
        vals = [r[key]["pass_rate"] for r in valid if key in r]
        return sum(vals) / len(vals) if vals else 0

    a_s, a_n, a_b = avg("single"), avg("naive"), avg("blind")
    a_so, a_g, a_r = avg("spec_only"), avg("guided"), avg("resolve")

    print(f"\n  Tasks: {len(valid)}")
    print(f"  Single:    {a_s:.1%}")
    print(f"  Naive:     {a_n:.1%}")
    print(f"  Blind:     {a_b:.1%}  (L3, no conflicts)")
    print(f"  SpecOnly:  {a_so:.1%}  (L0, no conflicts)")
    print(f"  Guided:    {a_g:.1%}  (L3, with conflicts)")
    print(f"  Resolve:   {a_r:.1%}  (L0, with conflicts)")
    print(f"\n  --- 2x2 Factorial ---")
    print(f"  Spec effect (L0 vs L3):     {(a_so-a_b)*100:+.1f}pp  (no conflicts)")
    print(f"  Spec effect (L0 vs L3):     {(a_r-a_g)*100:+.1f}pp  (with conflicts)")
    print(f"  Conflict info effect:       {(a_g-a_b)*100:+.1f}pp  (L3 spec)")
    print(f"  Conflict info effect:       {(a_r-a_so)*100:+.1f}pp  (L0 spec)")
    print(f"  Interaction:                {((a_r-a_so)-(a_g-a_b))*100:+.1f}pp")
    print(f"\n  Drop (S→N):       {(a_s-a_n)*100:+.1f}pp")
    print(f"  Recovery Blind:   {(a_b-a_n)*100:+.1f}pp")
    print(f"  Recovery SpecOnly:{(a_so-a_n)*100:+.1f}pp")
    print(f"  Recovery Guided:  {(a_g-a_n)*100:+.1f}pp")
    print(f"  Recovery Resolve: {(a_r-a_n)*100:+.1f}pp")

    # Conflict taxonomy
    all_ct = {}
    total_c = 0
    for r in valid:
        for ct, n in r.get("detect", {}).get("types", {}).items():
            all_ct[ct] = all_ct.get(ct, 0) + n
            total_c += n
    print(f"\n  Conflicts: {total_c}")
    for ct, n in sorted(all_ct.items(), key=lambda x: -x[1]):
        print(f"    {ct}: {n}")

    # Per-task table
    print(f"\n  {'Task':<18} {'S':>6} {'N':>6} {'Bl':>6} {'SO':>6} {'Gd':>6} {'Rs':>6} {'#C':>4}")
    print(f"  {'-'*16:<18} {'-'*6:>6} {'-'*6:>6} {'-'*6:>6} {'-'*6:>6} {'-'*6:>6} {'-'*6:>6} {'-'*4:>4}")
    for r in valid:
        so_rate = r.get("spec_only", {}).get("pass_rate", 0)
        print(f"  {r['task_id']:<18} {r['single']['pass_rate']:>5.0%}"
              f" {r['naive']['pass_rate']:>5.0%}"
              f" {r['blind']['pass_rate']:>5.0%}"
              f" {so_rate:>5.0%}"
              f" {r['guided']['pass_rate']:>5.0%}"
              f" {r['resolve']['pass_rate']:>5.0%}"
              f" {r.get('detect',{}).get('num_conflicts',0):>4}")

    print(f"\n  Total cost: ${cost:.2f}")

    with open(RESULTS_DIR / "summary.json", "w") as f:
        json.dump({
            "n": len(valid), "single": a_s, "naive": a_n, "blind": a_b,
            "spec_only": a_so, "guided": a_g, "resolve": a_r,
            "conflicts": total_c, "taxonomy": all_ct, "cost": cost,
            "factorial": {
                "spec_effect_no_conflicts": a_so - a_b,
                "spec_effect_with_conflicts": a_r - a_g,
                "conflict_info_effect_l3": a_g - a_b,
                "conflict_info_effect_l0": a_r - a_so,
                "interaction": (a_r - a_so) - (a_g - a_b),
            },
            "per_task": [{"id": r["task_id"], "s": r["single"]["pass_rate"],
                          "n": r["naive"]["pass_rate"], "b": r["blind"]["pass_rate"],
                          "so": r.get("spec_only", {}).get("pass_rate", 0),
                          "g": r["guided"]["pass_rate"], "r": r["resolve"]["pass_rate"],
                          "c": r.get("detect", {}).get("num_conflicts", 0)}
                         for r in valid],
        }, f, indent=2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--tasks", nargs="+")
    args = p.parse_args()
    ids = args.tasks or (PILOT_TASKS if args.pilot else FULL_TASKS)
    print(f"Running {len(ids)} tasks: {ids}")
    asyncio.run(run_experiment(ids))


if __name__ == "__main__":
    main()
