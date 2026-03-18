"""Tests for scripts/build_ambigclass.py — skeleton stripping and validation.

Tests L0-L3 stripping functions and validators against real ClassEval data.
No LLM calls needed — tests only pure functions.
"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from scripts.build_ambigclass import (
    strip_level_1,
    strip_level_3,
    validate_l0,
    validate_l1,
    validate_l2,
    validate_l3,
)

CLASSEVAL_DATA = Path("data/classeval/classeval_data.json")


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def all_tasks():
    with open(CLASSEVAL_DATA) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def task_map(all_tasks):
    return {t["task_id"]: t for t in all_tasks}


@pytest.fixture
def stock_tracker(task_map):
    """ClassEval_82 — StockPortfolioTracker. Rich docstrings with examples."""
    return task_map["ClassEval_82"]


@pytest.fixture
def access_filter(task_map):
    """ClassEval_0 — AccessGatewayFilter. Multiple methods with doctests."""
    return task_map["ClassEval_0"]


# A minimal synthetic skeleton for precise edge-case testing
SYNTHETIC_SKELETON = '''\
class Foo:
    """A foo class."""

    def __init__(self):
        self.items = []

    def add(self, x):
        """
        Add item x.
        :param x: int
        :return: None
        >>> f = Foo()
        >>> f.add(1)
        >>> f.items
        [1]

        """

    def count(self):
        """Return count of items."""

    def reset(self):
        """
        Reset items to empty.
        >>> f = Foo()
        >>> f.add(1)
        >>> f.reset()
        >>> f.items
        []

        """
'''


# ---------------------------------------------------------------------------
# L0: Full (identity)
# ---------------------------------------------------------------------------

class TestL0:
    def test_l0_is_identity(self, stock_tracker):
        """L0 should be the original skeleton, unchanged."""
        assert validate_l0(stock_tracker["skeleton"], stock_tracker["skeleton"])

    def test_l0_rejects_modification(self, stock_tracker):
        modified = stock_tracker["skeleton"] + "\n# extra"
        assert not validate_l0(stock_tracker["skeleton"], modified)


# ---------------------------------------------------------------------------
# L1: Remove doctest examples, keep descriptions
# ---------------------------------------------------------------------------

class TestL1:
    def test_removes_doctest_lines(self):
        """L1 should remove all >>> lines."""
        result = strip_level_1(SYNTHETIC_SKELETON)
        assert ">>>" not in result

    def test_keeps_descriptions(self):
        """L1 should keep description text."""
        result = strip_level_1(SYNTHETIC_SKELETON)
        assert "Add item x." in result
        assert ":param x: int" in result
        assert ":return: None" in result
        assert "Return count of items." in result
        assert "Reset items to empty." in result

    def test_keeps_class_docstring(self):
        result = strip_level_1(SYNTHETIC_SKELETON)
        assert "A foo class." in result

    def test_keeps_method_signatures(self):
        result = strip_level_1(SYNTHETIC_SKELETON)
        assert "def add(self, x):" in result
        assert "def count(self):" in result
        assert "def reset(self):" in result
        assert "def __init__(self):" in result

    def test_keeps_constructor_body(self):
        result = strip_level_1(SYNTHETIC_SKELETON)
        assert "self.items = []" in result

    def test_validates(self):
        result = strip_level_1(SYNTHETIC_SKELETON)
        assert validate_l1(result)

    def test_real_task_no_examples(self, stock_tracker):
        """On a real ClassEval task, L1 removes all >>> lines."""
        original = stock_tracker["skeleton"]
        result = strip_level_1(original)
        assert ">>>" not in result
        assert validate_l1(result)

    def test_real_task_keeps_descriptions(self, stock_tracker):
        result = strip_level_1(stock_tracker["skeleton"])
        # Should still have method descriptions
        assert "Add a stock" in result or "add_stock" in result

    def test_l1_shorter_than_l0(self, stock_tracker):
        """L1 should be shorter since doctest lines are removed."""
        original = stock_tracker["skeleton"]
        result = strip_level_1(original)
        assert len(result) < len(original)

    def test_multiple_tasks_no_examples(self, all_tasks):
        """Check L1 removes all examples across first 20 tasks."""
        for task in all_tasks[:20]:
            result = strip_level_1(task["skeleton"])
            for line in result.split("\n"):
                assert not line.strip().startswith(">>>"), (
                    f"{task['task_id']}: found >>> in L1: {line.strip()}"
                )


# ---------------------------------------------------------------------------
# L3: Remove all docstrings
# ---------------------------------------------------------------------------

class TestL3:
    def test_removes_all_docstrings(self):
        """L3 should have no triple-quoted strings at all."""
        result = strip_level_3(SYNTHETIC_SKELETON)
        assert '"""' not in result

    def test_keeps_method_signatures(self):
        result = strip_level_3(SYNTHETIC_SKELETON)
        assert "def add(self, x):" in result
        assert "def count(self):" in result
        assert "def reset(self):" in result
        assert "def __init__(self):" in result

    def test_keeps_constructor_body(self):
        result = strip_level_3(SYNTHETIC_SKELETON)
        assert "self.items = []" in result

    def test_keeps_class_definition(self):
        result = strip_level_3(SYNTHETIC_SKELETON)
        assert "class Foo:" in result

    def test_validates(self):
        result = strip_level_3(SYNTHETIC_SKELETON)
        assert validate_l3(result)

    def test_real_task_no_docstrings(self, stock_tracker):
        original = stock_tracker["skeleton"]
        result = strip_level_3(original)
        assert '"""' not in result
        assert validate_l3(result)

    def test_l3_shorter_than_l1(self, stock_tracker):
        l1 = strip_level_1(stock_tracker["skeleton"])
        l3 = strip_level_3(stock_tracker["skeleton"])
        assert len(l3) < len(l1)

    def test_real_task_keeps_signatures(self, stock_tracker):
        result = strip_level_3(stock_tracker["skeleton"])
        for m in stock_tracker["methods_info"]:
            assert f"def {m['method_name']}" in result, (
                f"Missing method {m['method_name']} in L3"
            )

    def test_multiple_tasks_no_docstrings(self, all_tasks):
        """Check L3 removes all docstrings across first 20 tasks."""
        for task in all_tasks[:20]:
            result = strip_level_3(task["skeleton"])
            assert '"""' not in result, (
                f"{task['task_id']}: found docstring in L3"
            )

    def test_single_line_docstring(self):
        """Handle single-line docstrings like: \"\"\"Short doc.\"\"\""""
        skel = 'class X:\n    """A class."""\n    def f(self):\n        """Do something."""\n'
        result = strip_level_3(skel)
        assert '"""' not in result
        assert "class X:" in result
        assert "def f(self):" in result


# ---------------------------------------------------------------------------
# L2 validation (can't test generation without LLM)
# ---------------------------------------------------------------------------

class TestL2Validation:
    def test_valid_l2(self):
        """L2 should have docstrings but be shorter than L0."""
        l0 = SYNTHETIC_SKELETON
        # Simulate L2: stripped-down docstrings
        l2 = '''\
class Foo:
    """A foo class."""

    def __init__(self):
        self.items = []

    def add(self, x):
        """Add item to the collection."""

    def count(self):
        """Return count of items."""

    def reset(self):
        """Reset the collection."""
'''
        assert validate_l2(l2, l0)

    def test_l2_rejects_no_docstrings(self):
        """If L2 has no docstrings (like L3), validation fails."""
        l0 = SYNTHETIC_SKELETON
        l3 = strip_level_3(SYNTHETIC_SKELETON)
        assert not validate_l2(l3, l0)

    def test_l2_rejects_longer_than_l0(self):
        """If L2 is longer than L0, validation fails."""
        l0 = SYNTHETIC_SKELETON
        longer = l0 + "\n# lots of extra content\n" * 20
        assert not validate_l2(longer, l0)


# ---------------------------------------------------------------------------
# Monotonicity: L0 > L1 > L3 in content
# ---------------------------------------------------------------------------

class TestMonotonicity:
    def test_length_decreasing(self, stock_tracker):
        """Content length should decrease: L0 > L1 > L3."""
        skel = stock_tracker["skeleton"]
        l0 = skel
        l1 = strip_level_1(skel)
        l3 = strip_level_3(skel)
        assert len(l0) > len(l1) > len(l3)

    def test_length_decreasing_multiple_tasks(self, all_tasks):
        """Check monotonicity across 20 tasks."""
        for task in all_tasks[:20]:
            skel = task["skeleton"]
            # Skip tasks with no doctests (L1 == L0 possible)
            if ">>>" not in skel:
                continue
            l0 = skel
            l1 = strip_level_1(skel)
            l3 = strip_level_3(skel)
            assert len(l0) >= len(l1) >= len(l3), (
                f"{task['task_id']}: L0={len(l0)} L1={len(l1)} L3={len(l3)}"
            )

    def test_l3_preserves_all_method_names(self, all_tasks):
        """L3 should preserve every method name across all tasks."""
        for task in all_tasks[:20]:
            l3 = strip_level_3(task["skeleton"])
            for m in task["methods_info"]:
                assert f"def {m['method_name']}" in l3, (
                    f"{task['task_id']}: missing {m['method_name']} in L3"
                )


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

class TestEdgeCases:
    def test_empty_skeleton(self):
        assert strip_level_1("") == ""
        assert strip_level_3("") == ""

    def test_no_docstrings(self):
        """Skeleton with no docstrings should pass through unchanged."""
        skel = "class X:\n    def f(self):\n        pass\n"
        assert strip_level_1(skel) == skel
        assert strip_level_3(skel) == skel

    def test_nested_quotes_in_code(self):
        """Triple quotes in code (not docstrings) — L3 might remove them."""
        skel = 'class X:\n    def f(self):\n        x = """not a docstring"""\n'
        # L1 should leave it alone (no >>>)
        assert strip_level_1(skel) == skel

    def test_multiline_docstring_with_blank_lines(self):
        skel = (
            'class X:\n'
            '    def f(self):\n'
            '        """\n'
            '        Do something.\n'
            '\n'
            '        With a blank line in between.\n'
            '        """\n'
        )
        l3 = strip_level_3(skel)
        assert '"""' not in l3
        assert "def f(self):" in l3

    def test_doctest_with_multiline_output(self):
        skel = (
            'class X:\n'
            '    def f(self):\n'
            '        """\n'
            '        Do something.\n'
            '        >>> f()\n'
            '        [1, 2,\n'
            '         3, 4]\n'
            '        """\n'
        )
        l1 = strip_level_1(skel)
        assert ">>>" not in l1
        assert "Do something." in l1
        # The continuation line [3, 4] should also be removed
        assert "[3, 4]" not in l1
