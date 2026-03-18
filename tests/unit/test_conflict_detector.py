"""Unit tests for AST-based semantic conflict detector."""

import pytest

from src.conflict_detector import (
    ClassAnalysis,
    Conflict,
    ConflictDetector,
    ConflictType,
    FieldInfo,
    MethodInfo,
)


@pytest.fixture
def detector():
    return ConflictDetector()


# ---------------------------------------------------------------------------
# analyze_class tests
# ---------------------------------------------------------------------------

class TestAnalyzeClass:
    def test_extracts_init_field_types(self, detector):
        code = '''
class Foo:
    def __init__(self):
        self.items = []
        self.lookup = {}
        self.count = 0
        self.name = "default"
'''
        analysis = detector.analyze_class(code)
        assert analysis.fields["items"].init_type == "list"
        assert analysis.fields["lookup"].init_type == "dict"
        assert analysis.fields["count"].init_type == "int"
        assert analysis.fields["name"].init_type == "str"

    def test_extracts_field_reads_and_writes(self, detector):
        code = '''
class Foo:
    def __init__(self):
        self.items = []

    def add(self, x):
        self.items.append(x)

    def get_count(self):
        return len(self.items)
'''
        analysis = detector.analyze_class(code)
        assert "add" in analysis.fields["items"].written_by
        assert "add" in analysis.fields["items"].read_by
        assert "get_count" in analysis.fields["items"].read_by

    def test_extracts_method_calls(self, detector):
        code = '''
class Foo:
    def process(self):
        self.validate()
        result = self.compute()
        return result
'''
        analysis = detector.analyze_class(code)
        assert "validate" in analysis.methods["process"].calls
        assert "compute" in analysis.methods["process"].calls

    def test_extracts_return_types(self, detector):
        code = '''
class Foo:
    def get_list(self):
        return []

    def get_bool(self):
        return True

    def get_none(self):
        return None

    def get_dict(self):
        return {}
'''
        analysis = detector.analyze_class(code)
        assert "list" in analysis.methods["get_list"].return_types
        assert "bool" in analysis.methods["get_bool"].return_types
        assert "None" in analysis.methods["get_none"].return_types
        assert "dict" in analysis.methods["get_dict"].return_types

    def test_extracts_field_operations(self, detector):
        code = '''
class Foo:
    def __init__(self):
        self.items = []
        self.data = {}

    def add(self, x):
        self.items.append(x)

    def update(self, k, v):
        self.data[k] = v

    def lookup(self, k):
        return self.data.get(k)
'''
        analysis = detector.analyze_class(code)
        assert "append" in analysis.methods["add"].field_operations["items"]
        assert "subscript_set" in analysis.methods["update"].field_operations["data"]
        assert "get" in analysis.methods["lookup"].field_operations["data"]

    def test_handles_syntax_error(self, detector):
        analysis = detector.analyze_class("def broken(:")
        assert analysis.fields == {}
        assert analysis.methods == {}

    def test_subscript_read_write(self, detector):
        code = '''
class Foo:
    def __init__(self):
        self.cache = {}

    def set_item(self, k, v):
        self.cache[k] = v

    def get_item(self, k):
        return self.cache[k]
'''
        analysis = detector.analyze_class(code)
        assert "set_item" in analysis.fields["cache"].written_by
        assert "get_item" in analysis.fields["cache"].read_by


# ---------------------------------------------------------------------------
# detect_conflicts tests
# ---------------------------------------------------------------------------

class TestDetectConflicts:
    def test_type_conflict_init_type(self, detector):
        """Agent A initializes self.items as list, Agent B as dict."""
        code_a = '''
class Foo:
    def __init__(self):
        self.items = []

    def add(self, x):
        self.items.append(x)
'''
        code_b = '''
class Foo:
    def __init__(self):
        self.items = {}

    def get(self, k):
        return self.items.get(k)
'''
        a = detector.analyze_class(code_a, "agent_a")
        b = detector.analyze_class(code_b, "agent_b")
        conflicts = detector.detect_conflicts(a, b)

        type_conflicts = [c for c in conflicts if c.conflict_type == ConflictType.TYPE]
        assert len(type_conflicts) >= 1
        assert any("self.items" in c.location for c in type_conflicts)

    def test_type_conflict_operations(self, detector):
        """Agent A uses list ops on self.data, Agent B uses dict ops."""
        code_a = '''
class Foo:
    def add(self, x):
        self.data.append(x)

    def sort_data(self):
        self.data.sort()
'''
        code_b = '''
class Foo:
    def lookup(self, k):
        return self.data.get(k)

    def set_item(self, k, v):
        self.data[k] = v
'''
        a = detector.analyze_class(code_a, "agent_a")
        b = detector.analyze_class(code_b, "agent_b")
        conflicts = detector.detect_conflicts(a, b)

        type_conflicts = [c for c in conflicts if c.conflict_type == ConflictType.TYPE]
        assert len(type_conflicts) >= 1

    def test_state_conflict(self, detector):
        """Agent A mutates self.items, Agent B reads with structural access."""
        code_a = '''
class Foo:
    def add(self, x):
        self.items.append(x)

    def remove(self, x):
        self.items.remove(x)
'''
        code_b = '''
class Foo:
    def get_item(self, idx):
        return self.items[idx]

    def has_key(self, k):
        return self.items.get(k)
'''
        a = detector.analyze_class(code_a, "agent_a")
        b = detector.analyze_class(code_b, "agent_b")
        conflicts = detector.detect_conflicts(
            a, b,
            boundary_a={"add", "remove"},
            boundary_b={"get_item", "has_key"},
        )

        state_conflicts = [c for c in conflicts if c.conflict_type == ConflictType.STATE]
        assert len(state_conflicts) >= 1

    def test_return_type_conflict(self, detector):
        """Same method returns different types in each agent's impl."""
        code_a = '''
class Foo:
    def find(self, x):
        if x in self.items:
            return x
        return None
'''
        code_b = '''
class Foo:
    def find(self, x):
        if x in self.items:
            return x
        return False
'''
        a = detector.analyze_class(code_a, "agent_a")
        b = detector.analyze_class(code_b, "agent_b")
        conflicts = detector.detect_conflicts(a, b)

        ret_conflicts = [c for c in conflicts if c.conflict_type == ConflictType.RETURN_TYPE]
        assert len(ret_conflicts) >= 1

    def test_protocol_conflict(self, detector):
        """Agent A calls self.validate(), Agent B doesn't."""
        code_a = '''
class Foo:
    def process(self):
        self.validate()
        return self.compute()
'''
        code_b = '''
class Foo:
    def execute(self):
        return self.compute()
'''
        a = detector.analyze_class(code_a, "agent_a")
        b = detector.analyze_class(code_b, "agent_b")
        conflicts = detector.detect_conflicts(
            a, b,
            boundary_a={"process"},
            boundary_b={"execute"},
        )

        proto_conflicts = [c for c in conflicts if c.conflict_type == ConflictType.PROTOCOL]
        assert len(proto_conflicts) >= 1

    def test_missing_dependency(self, detector):
        """Agent B calls a method that Agent A was supposed to implement but didn't."""
        code_a = '''
class Foo:
    def method_a(self):
        return 42
'''
        code_b = '''
class Foo:
    def method_b(self):
        return self.helper()
'''
        a = detector.analyze_class(code_a, "agent_a")
        b = detector.analyze_class(code_b, "agent_b")
        conflicts = detector.detect_conflicts(
            a, b,
            boundary_a={"method_a", "helper"},
            boundary_b={"method_b"},
        )

        dep_conflicts = [c for c in conflicts if c.conflict_type == ConflictType.MISSING_DEPENDENCY]
        assert len(dep_conflicts) >= 1

    def test_no_conflicts(self, detector):
        """Compatible implementations produce no conflicts."""
        code_a = '''
class Foo:
    def __init__(self):
        self.items = []

    def add(self, x):
        self.items.append(x)
'''
        code_b = '''
class Foo:
    def __init__(self):
        self.items = []

    def count(self):
        return len(self.items)
'''
        a = detector.analyze_class(code_a, "agent_a")
        b = detector.analyze_class(code_b, "agent_b")
        conflicts = detector.detect_conflicts(a, b)

        # Should have no high-severity conflicts
        high = [c for c in conflicts if c.severity == "high"]
        assert len(high) == 0


# ---------------------------------------------------------------------------
# format_conflicts tests
# ---------------------------------------------------------------------------

class TestFormatConflicts:
    def test_format_empty(self, detector):
        result = detector.format_conflicts([])
        assert "No semantic conflicts" in result

    def test_format_conflicts(self, detector):
        conflicts = [
            Conflict(
                conflict_type=ConflictType.TYPE,
                location="field: self.items",
                description="Type mismatch",
                agent_a_detail="list",
                agent_b_detail="dict",
                severity="high",
            ),
        ]
        result = detector.format_conflicts(conflicts)
        assert "1 semantic conflict" in result
        assert "type_conflict" in result
        assert "self.items" in result


# ---------------------------------------------------------------------------
# Real ClassEval-like examples
# ---------------------------------------------------------------------------

class TestRealWorldPatterns:
    def test_stock_portfolio_conflict(self, detector):
        """Simulates the StockPortfolio scenario from the plan."""
        code_a = '''
class StockPortfolioTracker:
    def __init__(self, cash_balance):
        self.portfolio = []
        self.cash_balance = cash_balance

    def add_stock(self, stock):
        for existing in self.portfolio:
            if existing["name"] == stock["name"]:
                existing["shares"] += stock["shares"]
                return
        self.portfolio.append(stock)

    def remove_stock(self, name):
        self.portfolio = [s for s in self.portfolio if s["name"] != name]
'''
        code_b = '''
class StockPortfolioTracker:
    def __init__(self, cash_balance):
        self.portfolio = {}
        self.cash_balance = cash_balance

    def calculate_portfolio_value(self):
        total = 0
        for name, info in self.portfolio.items():
            total += info["shares"] * info["price"]
        return total + self.cash_balance

    def get_portfolio_summary(self):
        return {name: info for name, info in self.portfolio.items()}
'''
        a = detector.analyze_class(code_a, "agent_a")
        b = detector.analyze_class(code_b, "agent_b")
        conflicts = detector.detect_conflicts(
            a, b,
            boundary_a={"add_stock", "remove_stock"},
            boundary_b={"calculate_portfolio_value", "get_portfolio_summary"},
        )

        # Should detect type conflict on self.portfolio (list vs dict)
        type_conflicts = [c for c in conflicts if c.conflict_type == ConflictType.TYPE]
        assert len(type_conflicts) >= 1
        assert any("portfolio" in c.location for c in type_conflicts)

    def test_music_player_conflict(self, detector):
        """Agent A uses list for playlist, Agent B uses dict-like access."""
        code_a = '''
class MusicPlayer:
    def __init__(self):
        self.playlist = []
        self.current_index = 0

    def add_song(self, song):
        self.playlist.append(song)

    def remove_song(self, song):
        self.playlist.remove(song)
'''
        code_b = '''
class MusicPlayer:
    def __init__(self):
        self.playlist = []
        self.current_index = 0

    def play(self):
        if not self.playlist:
            return None
        return self.playlist[self.current_index]

    def next_song(self):
        self.current_index += 1
        if self.current_index >= len(self.playlist):
            self.current_index = 0
        return self.playlist[self.current_index]
'''
        a = detector.analyze_class(code_a, "agent_a")
        b = detector.analyze_class(code_b, "agent_b")

        # Both use list — should have fewer/no type conflicts
        conflicts = detector.detect_conflicts(
            a, b,
            boundary_a={"add_song", "remove_song"},
            boundary_b={"play", "next_song"},
        )
        type_conflicts = [c for c in conflicts if c.conflict_type == ConflictType.TYPE]
        # No type conflict here since both use list
        assert len(type_conflicts) == 0
