"""Tests for scripts/divergence_experiment.py — divergence detection logic.

Tests pure functions: strip_fences, run_tests, extract_failures,
execute_scenario, compare_implementations, compute_divergence, majority_select.
No LLM calls needed.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from scripts.divergence_experiment import (
    strip_fences,
    run_tests,
    extract_failures,
    _format_call_args,
    execute_scenario,
    compare_implementations,
    compute_divergence,
    majority_select,
)


# ---------------------------------------------------------------------------
# strip_fences
# ---------------------------------------------------------------------------

class TestStripFences:
    def test_python_fences(self):
        assert strip_fences("```python\nprint('hi')\n```") == "print('hi')"

    def test_json_fences(self):
        assert strip_fences('```json\n{"a": 1}\n```') == '{"a": 1}'

    def test_bare_fences(self):
        assert strip_fences("```\ncode\n```") == "code"

    def test_no_fences(self):
        assert strip_fences("just code") == "just code"

    def test_whitespace(self):
        assert strip_fences("  \n```python\ncode\n```\n  ") == "code"


# ---------------------------------------------------------------------------
# _format_call_args
# ---------------------------------------------------------------------------

class TestFormatCallArgs:
    def test_dict_args(self):
        result = _format_call_args({"name": "AAPL", "qty": 10})
        assert "name='AAPL'" in result
        assert "qty=10" in result

    def test_list_args(self):
        result = _format_call_args([1, "hello", True])
        assert result == "1, 'hello', True"

    def test_single_arg(self):
        result = _format_call_args(42)
        assert result == "42"

    def test_empty(self):
        assert _format_call_args(None) == ""
        assert _format_call_args("") == ""  # empty string is falsy

    def test_string_arg(self):
        result = _format_call_args("test")
        assert result == "'test'"


# ---------------------------------------------------------------------------
# run_tests — uses real subprocess execution
# ---------------------------------------------------------------------------

class TestRunTests:
    def test_passing_code(self):
        code = (
            "class Adder:\n"
            "    def add(self, a, b):\n"
            "        return a + b\n"
        )
        test_code = (
            "import unittest\n"
            "class TestAdder(unittest.TestCase):\n"
            "    def test_add(self):\n"
            "        self.assertEqual(Adder().add(1, 2), 3)\n"
            "    def test_add_neg(self):\n"
            "        self.assertEqual(Adder().add(-1, 1), 0)\n"
        )
        result = run_tests(code, test_code, [])
        assert result["pass_rate"] == 1.0
        assert result["passed"] == 2
        assert result["total"] == 2

    def test_failing_code(self):
        code = (
            "class Adder:\n"
            "    def add(self, a, b):\n"
            "        return a - b  # wrong!\n"
        )
        test_code = (
            "import unittest\n"
            "class TestAdder(unittest.TestCase):\n"
            "    def test_add(self):\n"
            "        self.assertEqual(Adder().add(1, 2), 3)\n"
        )
        result = run_tests(code, test_code, [])
        assert result["pass_rate"] == 0.0
        assert result["failed"] >= 1

    def test_partial_pass(self):
        code = (
            "class Calc:\n"
            "    def add(self, a, b):\n"
            "        return a + b\n"
            "    def sub(self, a, b):\n"
            "        return a + b  # wrong!\n"
        )
        test_code = (
            "import unittest\n"
            "class TestCalc(unittest.TestCase):\n"
            "    def test_add(self):\n"
            "        self.assertEqual(Calc().add(1, 2), 3)\n"
            "    def test_sub(self):\n"
            "        self.assertEqual(Calc().sub(5, 3), 2)\n"
        )
        result = run_tests(code, test_code, [])
        assert result["pass_rate"] == 0.5
        assert result["passed"] == 1
        assert result["failed"] == 1

    def test_import_statement_list(self):
        code = (
            "class MathHelper:\n"
            "    def sqrt(self, x):\n"
            "        return math.sqrt(x)\n"
        )
        test_code = (
            "import unittest\n"
            "class TestMath(unittest.TestCase):\n"
            "    def test_sqrt(self):\n"
            "        self.assertAlmostEqual(MathHelper().sqrt(4), 2.0)\n"
        )
        result = run_tests(code, test_code, ["import math"])
        assert result["pass_rate"] == 1.0

    def test_timeout(self):
        code = (
            "class Slow:\n"
            "    def run(self):\n"
            "        import time; time.sleep(100)\n"
        )
        test_code = (
            "import unittest\n"
            "class TestSlow(unittest.TestCase):\n"
            "    def test_run(self):\n"
            "        Slow().run()\n"
        )
        result = run_tests(code, test_code, [], timeout=2)
        assert result["pass_rate"] == 0
        assert "TIMEOUT" in result["output"]

    def test_syntax_error(self):
        code = "class Broken:\n    def f(self)\n"  # missing colon
        test_code = (
            "import unittest\n"
            "class TestBroken(unittest.TestCase):\n"
            "    def test_f(self):\n"
            "        pass\n"
        )
        result = run_tests(code, test_code, [])
        # Should get errors, not crash
        assert result["pass_rate"] == 0


# ---------------------------------------------------------------------------
# extract_failures
# ---------------------------------------------------------------------------

class TestExtractFailures:
    def test_extracts_failed_lines(self):
        output = (
            "test_foo.py::test_a PASSED\n"
            "test_foo.py::test_b FAILED\n"
            "E       AssertionError: 1 != 2\n"
            "= short test summary info =\n"
            "FAILED test_foo.py::test_b - AssertionError\n"
        )
        result = extract_failures(output)
        assert "FAILED" in result
        assert "AssertionError" in result

    def test_empty_output(self):
        assert extract_failures("") == ""

    def test_all_pass(self):
        output = "test_a PASSED\ntest_b PASSED\n"
        result = extract_failures(output)
        assert result == ""


# ---------------------------------------------------------------------------
# execute_scenario — runs real Python code in subprocess
# ---------------------------------------------------------------------------

class TestExecuteScenario:
    def test_simple_observation(self):
        code = (
            "class Counter:\n"
            "    def __init__(self):\n"
            "        self.count = 0\n"
            "    def increment(self):\n"
            "        self.count += 1\n"
        )
        scenario = {
            "method": "increment",
            "setup": [],
            "probe": ["increment", {}],
            "observe": "obj.count",
        }
        result = execute_scenario(code, "", scenario, "Counter")
        assert result == "1"

    def test_with_setup(self):
        code = (
            "class Stack:\n"
            "    def __init__(self):\n"
            "        self.items = []\n"
            "    def push(self, x):\n"
            "        self.items.append(x)\n"
            "    def size(self):\n"
            "        return len(self.items)\n"
        )
        scenario = {
            "method": "size",
            "setup": [["push", [1]], ["push", [2]]],
            "probe": ["size", {}],
            "observe": "probe_result",
        }
        result = execute_scenario(code, "", scenario, "Stack")
        assert result == "2"

    def test_dict_args(self):
        code = (
            "class Portfolio:\n"
            "    def __init__(self):\n"
            "        self.stocks = []\n"
            "    def add(self, name, qty):\n"
            "        self.stocks.append({'name': name, 'qty': qty})\n"
        )
        scenario = {
            "method": "add",
            "setup": [],
            "probe": ["add", {"name": "AAPL", "qty": 10}],
            "observe": "len(obj.stocks)",
        }
        result = execute_scenario(code, "", scenario, "Portfolio")
        assert result == "1"

    def test_error_handling(self):
        code = (
            "class Broken:\n"
            "    def __init__(self):\n"
            "        pass\n"
            "    def crash(self):\n"
            "        raise ValueError('boom')\n"
        )
        scenario = {
            "method": "crash",
            "setup": [],
            "probe": ["crash", {}],
            "observe": "probe_result",
        }
        result = execute_scenario(code, "", scenario, "Broken")
        assert result.startswith("ERROR:")
        assert "ValueError" in result

    def test_timeout_protection(self):
        code = (
            "class Slow:\n"
            "    def __init__(self):\n"
            "        pass\n"
            "    def hang(self):\n"
            "        import time; time.sleep(100)\n"
        )
        scenario = {
            "method": "hang",
            "setup": [],
            "probe": ["hang", {}],
            "observe": "probe_result",
        }
        result = execute_scenario(code, "", scenario, "Slow", timeout=2)
        assert result == "TIMEOUT"

    def test_return_value_observation(self):
        code = (
            "class Math:\n"
            "    def __init__(self):\n"
            "        pass\n"
            "    def double(self, x):\n"
            "        return x * 2\n"
        )
        scenario = {
            "method": "double",
            "setup": [],
            "probe": ["double", [5]],
            "observe": "probe_result",
        }
        result = execute_scenario(code, "", scenario, "Math")
        assert result == "10"


# ---------------------------------------------------------------------------
# compare_implementations + compute_divergence
# ---------------------------------------------------------------------------

# Two implementations that agree on everything
IMPL_AGREE_A = (
    "class Adder:\n"
    "    def __init__(self):\n"
    "        self.total = 0\n"
    "    def add(self, x):\n"
    "        self.total += x\n"
    "    def get(self):\n"
    "        return self.total\n"
)

IMPL_AGREE_B = (
    "class Adder:\n"
    "    def __init__(self):\n"
    "        self.total = 0\n"
    "    def add(self, x):\n"
    "        self.total += x\n"
    "    def get(self):\n"
    "        return self.total\n"
)

# Implementation that diverges (add replaces instead of accumulating)
IMPL_DIVERGE = (
    "class Adder:\n"
    "    def __init__(self):\n"
    "        self.total = 0\n"
    "    def add(self, x):\n"
    "        self.total = x  # replaces instead of adding!\n"
    "    def get(self):\n"
    "        return self.total\n"
)

TASK_ADDER = {
    "class_name": "Adder",
    "class_constructor": (
        "class Adder:\n"
        "    def __init__(self):\n"
        "        self.total = 0\n"
    ),
    "methods_info": [
        {"method_name": "add"},
        {"method_name": "get"},
    ],
}


class TestCompareImplementations:
    def test_agreement(self):
        """When all implementations agree, no divergence."""
        impls = [
            {"id": 0, "code": IMPL_AGREE_A},
            {"id": 1, "code": IMPL_AGREE_B},
        ]
        scenarios = [
            {
                "method": "add",
                "setup": [],
                "probe": ["add", [5]],
                "observe": "obj.total",
            },
            {
                "method": "get",
                "setup": [["add", [3]]],
                "probe": ["get", {}],
                "observe": "probe_result",
            },
        ]
        results = compare_implementations(impls, scenarios, TASK_ADDER)

        assert "add" in results
        assert "get" in results
        assert results["add"]["divergence_score"] == 0.0
        assert results["get"]["divergence_score"] == 0.0

    def test_divergence_detected(self):
        """When implementations disagree, divergence should be detected."""
        impls = [
            {"id": 0, "code": IMPL_AGREE_A},
            {"id": 1, "code": IMPL_AGREE_B},
            {"id": 2, "code": IMPL_DIVERGE},
        ]
        # After adding 3 then 5, total should be 8 (agree) vs 5 (diverge)
        scenarios = [
            {
                "method": "add",
                "setup": [["add", [3]]],
                "probe": ["add", [5]],
                "observe": "obj.total",
            },
        ]
        results = compare_implementations(impls, scenarios, TASK_ADDER)

        assert results["add"]["divergence_score"] > 0
        assert results["add"]["scenarios"][0]["divergent"] is True
        # Check clusters
        clusters = results["add"]["scenarios"][0]["clusters"]
        assert len(clusters) == 2  # two different observations

    def test_single_implementation(self):
        """Single implementation should show no divergence."""
        impls = [{"id": 0, "code": IMPL_AGREE_A}]
        scenarios = [
            {
                "method": "add",
                "setup": [],
                "probe": ["add", [5]],
                "observe": "obj.total",
            },
        ]
        results = compare_implementations(impls, scenarios, TASK_ADDER)
        assert results["add"]["divergence_score"] == 0.0


class TestComputeDivergence:
    def test_no_divergence(self):
        method_results = {
            "add": {"divergence_score": 0.0, "scenarios": [], "n_divergent": 0, "n_total": 2},
            "get": {"divergence_score": 0.0, "scenarios": [], "n_divergent": 0, "n_total": 1},
        }
        div = compute_divergence(method_results)
        assert div["overall_score"] == 0.0
        assert div["per_method"]["add"] == 0.0
        assert div["per_method"]["get"] == 0.0

    def test_partial_divergence(self):
        method_results = {
            "add": {"divergence_score": 0.5, "scenarios": [], "n_divergent": 1, "n_total": 2},
            "get": {"divergence_score": 0.0, "scenarios": [], "n_divergent": 0, "n_total": 1},
        }
        div = compute_divergence(method_results)
        assert div["overall_score"] == 0.25  # mean(0.5, 0.0)
        assert div["most_divergent"][0] == ("add", 0.5)

    def test_full_divergence(self):
        method_results = {
            "add": {"divergence_score": 1.0, "scenarios": [], "n_divergent": 2, "n_total": 2},
            "get": {"divergence_score": 1.0, "scenarios": [], "n_divergent": 1, "n_total": 1},
        }
        div = compute_divergence(method_results)
        assert div["overall_score"] == 1.0

    def test_empty(self):
        div = compute_divergence({})
        assert div["overall_score"] == 0.0


# ---------------------------------------------------------------------------
# majority_select
# ---------------------------------------------------------------------------

class TestMajoritySelect:
    def test_picks_majority(self):
        """Should pick the implementation in the majority cluster."""
        impls = [
            {"id": 0, "code": IMPL_AGREE_A},
            {"id": 1, "code": IMPL_AGREE_B},
            {"id": 2, "code": IMPL_DIVERGE},
        ]
        method_results = {
            "add": {
                "scenarios": [
                    {
                        "clusters": {
                            "8": [0, 1],  # majority: add accumulates
                            "5": [2],     # minority: add replaces
                        },
                        "divergent": True,
                    }
                ],
            },
        }
        selected = majority_select(impls, method_results, TASK_ADDER)
        # Should select impl 0 or 1 (both in majority)
        assert selected in [IMPL_AGREE_A, IMPL_AGREE_B]

    def test_empty_implementations(self):
        result = majority_select([], {}, TASK_ADDER)
        assert result == ""

    def test_single_implementation(self):
        impls = [{"id": 0, "code": IMPL_AGREE_A}]
        method_results = {
            "add": {
                "scenarios": [
                    {"clusters": {"5": [0]}, "divergent": False}
                ],
            },
        }
        selected = majority_select(impls, method_results, TASK_ADDER)
        assert selected == IMPL_AGREE_A

    def test_all_errors_fallback(self):
        """When all observations are errors, should still return something."""
        impls = [
            {"id": 0, "code": IMPL_AGREE_A},
            {"id": 1, "code": IMPL_AGREE_B},
        ]
        method_results = {
            "add": {
                "scenarios": [
                    {
                        "clusters": {
                            "ERROR:TypeError: bad": [0, 1],
                        },
                        "divergent": False,
                    }
                ],
            },
        }
        selected = majority_select(impls, method_results, TASK_ADDER)
        # Should still return something (fallback)
        assert selected in [IMPL_AGREE_A, IMPL_AGREE_B]


# ---------------------------------------------------------------------------
# Integration: full pipeline on synthetic data
# ---------------------------------------------------------------------------

class TestIntegrationPipeline:
    """End-to-end test: compare_implementations -> compute_divergence ->
    majority_select using real subprocess execution."""

    def test_full_pipeline_agreement(self):
        impls = [
            {"id": 0, "code": IMPL_AGREE_A},
            {"id": 1, "code": IMPL_AGREE_B},
        ]
        scenarios = [
            {
                "method": "add",
                "setup": [],
                "probe": ["add", [5]],
                "observe": "obj.total",
            },
            {
                "method": "get",
                "setup": [["add", [3]]],
                "probe": ["get", {}],
                "observe": "probe_result",
            },
        ]

        # Compare
        method_results = compare_implementations(impls, scenarios, TASK_ADDER)

        # Divergence
        divergence = compute_divergence(method_results)
        assert divergence["overall_score"] == 0.0

        # Majority (trivial — they agree)
        selected = majority_select(impls, method_results, TASK_ADDER)
        assert selected in [IMPL_AGREE_A, IMPL_AGREE_B]

    def test_full_pipeline_divergence(self):
        impls = [
            {"id": 0, "code": IMPL_AGREE_A},
            {"id": 1, "code": IMPL_AGREE_B},
            {"id": 2, "code": IMPL_DIVERGE},
        ]
        scenarios = [
            {
                "method": "add",
                "description": "Accumulation test",
                "setup": [["add", [3]]],
                "probe": ["add", [5]],
                "observe": "obj.total",
            },
            {
                "method": "get",
                "setup": [["add", [7]]],
                "probe": ["get", {}],
                "observe": "probe_result",
            },
        ]

        method_results = compare_implementations(impls, scenarios, TASK_ADDER)
        divergence = compute_divergence(method_results)

        # 'add' should show divergence, 'get' should agree
        assert divergence["per_method"]["add"] > 0
        assert divergence["per_method"]["get"] == 0.0
        assert divergence["overall_score"] > 0

        # Majority should pick the accumulating implementation
        selected = majority_select(impls, method_results, TASK_ADDER)
        assert selected in [IMPL_AGREE_A, IMPL_AGREE_B]
