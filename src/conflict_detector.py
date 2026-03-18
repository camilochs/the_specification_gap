"""AST-based semantic conflict detector for multi-agent code generation.

Analyzes independently-generated code modules for type conflicts, state conflicts,
return type conflicts, protocol conflicts, and missing dependencies — BEFORE integration.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ConflictType(str, Enum):
    TYPE = "type_conflict"
    STATE = "state_conflict"
    RETURN_TYPE = "return_type_conflict"
    PROTOCOL = "protocol_conflict"
    MISSING_DEPENDENCY = "missing_dependency"


@dataclass
class FieldInfo:
    """Information about a class field (self.x)."""
    name: str
    init_type: str | None = None  # Inferred type from __init__
    read_by: set[str] = field(default_factory=set)
    written_by: set[str] = field(default_factory=set)
    operations: dict[str, list[str]] = field(default_factory=dict)  # method -> [ops]


@dataclass
class MethodInfo:
    """Information about a class method."""
    name: str
    fields_read: set[str] = field(default_factory=set)
    fields_written: set[str] = field(default_factory=set)
    calls: set[str] = field(default_factory=set)  # self.method() calls
    return_types: set[str] = field(default_factory=set)  # inferred return types
    field_operations: dict[str, list[str]] = field(default_factory=dict)  # field -> [ops]


@dataclass
class ClassAnalysis:
    """Full analysis of a class implementation."""
    fields: dict[str, FieldInfo] = field(default_factory=dict)
    methods: dict[str, MethodInfo] = field(default_factory=dict)
    source_label: str = ""  # "agent_a" or "agent_b"


@dataclass
class Conflict:
    """A detected semantic conflict between two agent implementations."""
    conflict_type: ConflictType
    location: str  # e.g., "field: self.portfolio" or "method: add_stock"
    description: str
    agent_a_detail: str
    agent_b_detail: str
    severity: str = "medium"  # low, medium, high


def _infer_type(node: ast.expr) -> str | None:
    """Infer the type of an expression from its AST node."""
    if isinstance(node, ast.List):
        return "list"
    if isinstance(node, ast.Dict):
        return "dict"
    if isinstance(node, ast.Set):
        return "set"
    if isinstance(node, ast.Tuple):
        return "tuple"
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            return "bool"
        if isinstance(node.value, str):
            return "str"
        if isinstance(node.value, int):
            return "int"
        if isinstance(node.value, float):
            return "float"
        if node.value is None:
            return "None"
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name):
            return node.func.id  # e.g., dict(), list(), set()
        if isinstance(node.func, ast.Attribute):
            return None  # too complex to infer
    if isinstance(node, ast.ListComp):
        return "list"
    if isinstance(node, ast.DictComp):
        return "dict"
    if isinstance(node, ast.SetComp):
        return "set"
    return None


def _infer_return_type(node: ast.expr | None) -> str:
    """Infer the type of a return value."""
    if node is None:
        return "None"
    t = _infer_type(node)
    if t:
        return t
    if isinstance(node, ast.BoolOp):
        return "bool"
    if isinstance(node, ast.Compare):
        return "bool"
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return "bool"
    if isinstance(node, ast.Constant):
        if node.value is True or node.value is False:
            return "bool"
    if isinstance(node, ast.BinOp):
        if isinstance(node.op, ast.Add):
            lt = _infer_type(node.left)
            if lt:
                return lt
    if isinstance(node, ast.IfExp):
        return "conditional"
    if isinstance(node, ast.Name):
        return f"var:{node.id}"
    return "unknown"


def _get_operation(node: ast.AST) -> str | None:
    """Determine what operation is being performed on an attribute access."""
    # node is the parent context
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Attribute):
            return node.func.attr  # e.g., append, update, pop
    return None


class _MethodVisitor(ast.NodeVisitor):
    """Visits a single method body to extract field access patterns."""

    def __init__(self, method_name: str):
        self.info = MethodInfo(name=method_name)
        self._in_call = False

    def visit_Attribute(self, node: ast.Attribute):
        # Check if this is self.something
        if isinstance(node.value, ast.Name) and node.value.id == "self":
            field_name = node.attr
            # Skip method calls (self.method())
            # We handle calls separately
            if isinstance(node.ctx, ast.Load):
                self.info.fields_read.add(field_name)
            elif isinstance(node.ctx, (ast.Store, ast.Del)):
                self.info.fields_written.add(field_name)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call):
        # Check for self.method() calls
        if isinstance(node.func, ast.Attribute):
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "self":
                method_name = node.func.attr
                self.info.calls.add(method_name)

                # Check if this is an operation on a field: self.field.append(x)
                # This is handled differently — the outer attribute is the field
            elif isinstance(node.func.value, ast.Attribute):
                # self.field.method() pattern
                inner = node.func.value
                if isinstance(inner.value, ast.Name) and inner.value.id == "self":
                    field_name = inner.attr
                    op = node.func.attr
                    self.info.fields_read.add(field_name)
                    if op in ("append", "extend", "insert", "add", "update",
                              "pop", "remove", "clear", "sort", "reverse",
                              "discard", "setdefault"):
                        self.info.fields_written.add(field_name)
                    ops = self.info.field_operations.setdefault(field_name, [])
                    ops.append(op)
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript):
        # self.field[key] = value
        if isinstance(node.value, ast.Attribute):
            if isinstance(node.value.value, ast.Name) and node.value.value.id == "self":
                field_name = node.value.attr
                self.info.fields_read.add(field_name)
                if isinstance(node.ctx, (ast.Store, ast.Del)):
                    self.info.fields_written.add(field_name)
                    ops = self.info.field_operations.setdefault(field_name, [])
                    if isinstance(node.ctx, ast.Store):
                        ops.append("subscript_set")
                    else:
                        ops.append("subscript_del")
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return):
        ret_type = _infer_return_type(node.value)
        self.info.return_types.add(ret_type)
        self.generic_visit(node)


class _ClassVisitor(ast.NodeVisitor):
    """Visits a class definition to extract field and method info."""

    def __init__(self):
        self.fields: dict[str, FieldInfo] = {}
        self.methods: dict[str, MethodInfo] = {}

    def visit_ClassDef(self, node: ast.ClassDef):
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self._visit_method(item)
        # Don't recurse into nested classes

    def _visit_method(self, node: ast.FunctionDef | ast.AsyncFunctionDef):
        method_name = node.name
        visitor = _MethodVisitor(method_name)
        visitor.visit(node)
        method_info = visitor.info

        # If this is __init__, extract field types
        if method_name == "__init__":
            self._extract_init_types(node)

        self.methods[method_name] = method_info

        # Update field info
        for fname in method_info.fields_read | method_info.fields_written:
            if fname not in self.fields:
                self.fields[fname] = FieldInfo(name=fname)
            fi = self.fields[fname]
            if fname in method_info.fields_read:
                fi.read_by.add(method_name)
            if fname in method_info.fields_written:
                fi.written_by.add(method_name)
            if fname in method_info.field_operations:
                fi.operations.setdefault(method_name, []).extend(
                    method_info.field_operations[fname]
                )

    def _extract_init_types(self, node: ast.FunctionDef | ast.AsyncFunctionDef):
        """Extract field type assignments from __init__."""
        for stmt in ast.walk(node):
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if (isinstance(target, ast.Attribute)
                            and isinstance(target.value, ast.Name)
                            and target.value.id == "self"):
                        fname = target.attr
                        if fname not in self.fields:
                            self.fields[fname] = FieldInfo(name=fname)
                        self.fields[fname].init_type = _infer_type(stmt.value)


class ConflictDetector:
    """Detects semantic conflicts between two independent implementations of class methods."""

    def analyze_class(self, code: str, label: str = "") -> ClassAnalysis:
        """Parse code and extract field types, method patterns, call graph, return types."""
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return ClassAnalysis(source_label=label)

        visitor = _ClassVisitor()
        visitor.visit(tree)

        return ClassAnalysis(
            fields=visitor.fields,
            methods=visitor.methods,
            source_label=label,
        )

    def detect_conflicts(
        self,
        analysis_a: ClassAnalysis,
        analysis_b: ClassAnalysis,
        boundary_a: set[str] | None = None,
        boundary_b: set[str] | None = None,
    ) -> list[Conflict]:
        """Compare two analyses for semantic conflicts.

        boundary_a/b: methods assigned to agent A/B. If provided, only
        cross-boundary conflicts are reported.
        """
        conflicts: list[Conflict] = []

        conflicts.extend(self._detect_type_conflicts(analysis_a, analysis_b))
        conflicts.extend(self._detect_state_conflicts(analysis_a, analysis_b, boundary_a, boundary_b))
        conflicts.extend(self._detect_return_type_conflicts(analysis_a, analysis_b, boundary_a, boundary_b))
        conflicts.extend(self._detect_protocol_conflicts(analysis_a, analysis_b, boundary_a, boundary_b))
        conflicts.extend(self._detect_missing_dependencies(analysis_a, analysis_b, boundary_a, boundary_b))

        return conflicts

    def _detect_type_conflicts(
        self, a: ClassAnalysis, b: ClassAnalysis
    ) -> list[Conflict]:
        """Detect fields used with incompatible types/operations."""
        conflicts = []
        shared_fields = set(a.fields) & set(b.fields)

        for fname in shared_fields:
            fa, fb = a.fields[fname], b.fields[fname]

            # Check init type disagreement (if both set it)
            if fa.init_type and fb.init_type and fa.init_type != fb.init_type:
                conflicts.append(Conflict(
                    conflict_type=ConflictType.TYPE,
                    location=f"field: self.{fname}",
                    description=f"Agents disagree on type of self.{fname}",
                    agent_a_detail=f"Initializes as {fa.init_type}",
                    agent_b_detail=f"Initializes as {fb.init_type}",
                    severity="high",
                ))

            # Check operation incompatibility
            a_ops = set()
            for ops_list in fa.operations.values():
                a_ops.update(ops_list)
            b_ops = set()
            for ops_list in fb.operations.values():
                b_ops.update(ops_list)

            if a_ops and b_ops:
                # List-like ops vs dict-like ops
                list_ops = {"append", "extend", "insert", "sort", "reverse", "index"}
                dict_ops = {"keys", "values", "items", "get", "setdefault", "subscript_set", "subscript_del"}

                a_list = bool(a_ops & list_ops)
                a_dict = bool(a_ops & dict_ops)
                b_list = bool(b_ops & list_ops)
                b_dict = bool(b_ops & dict_ops)

                if (a_list and b_dict) or (a_dict and b_list):
                    conflicts.append(Conflict(
                        conflict_type=ConflictType.TYPE,
                        location=f"field: self.{fname}",
                        description=f"Agents use self.{fname} as different data structures",
                        agent_a_detail=f"Operations: {sorted(a_ops)}",
                        agent_b_detail=f"Operations: {sorted(b_ops)}",
                        severity="high",
                    ))

        return conflicts

    def _detect_state_conflicts(
        self, a: ClassAnalysis, b: ClassAnalysis,
        boundary_a: set[str] | None, boundary_b: set[str] | None,
    ) -> list[Conflict]:
        """Detect inconsistent state mutation patterns across agent boundary."""
        conflicts = []
        shared_fields = set(a.fields) & set(b.fields)

        for fname in shared_fields:
            fa, fb = a.fields[fname], b.fields[fname]

            a_writers = fa.written_by
            b_readers = fb.read_by
            a_readers = fa.read_by
            b_writers = fb.written_by

            # Cross-boundary write-read: A writes, B reads (or vice versa)
            if boundary_a and boundary_b:
                cross_a_write_b_read = bool(
                    (a_writers & boundary_a) and (b_readers & boundary_b)
                )
                cross_b_write_a_read = bool(
                    (b_writers & boundary_b) and (a_readers & boundary_a)
                )
            else:
                cross_a_write_b_read = bool(a_writers and b_readers)
                cross_b_write_a_read = bool(b_writers and a_readers)

            if not (cross_a_write_b_read or cross_b_write_a_read):
                continue

            # Collect operations from both sides
            a_all_ops = set()
            for ops_list in fa.operations.values():
                a_all_ops.update(ops_list)
            b_all_ops = set()
            for ops_list in fb.operations.values():
                b_all_ops.update(ops_list)

            mutating_ops = {"append", "extend", "insert", "pop", "remove",
                            "update", "clear", "add", "discard"}
            access_ops = {"subscript_set", "subscript_del", "index", "get",
                          "keys", "values", "items"}

            # Case 1: writer mutates structure, reader uses structural access
            writer_ops = a_all_ops if cross_a_write_b_read else b_all_ops
            reader_ops = b_all_ops if cross_a_write_b_read else a_all_ops

            if writer_ops & mutating_ops and reader_ops & access_ops:
                conflicts.append(Conflict(
                    conflict_type=ConflictType.STATE,
                    location=f"field: self.{fname}",
                    description=(
                        f"Cross-boundary state mutation: self.{fname} is mutated "
                        f"by one agent and accessed structurally by the other"
                    ),
                    agent_a_detail=f"Operations in A: {sorted(a_all_ops)}",
                    agent_b_detail=f"Operations in B: {sorted(b_all_ops)}",
                    severity="medium",
                ))
            # Case 2: both sides write the same field (potential overwrite conflict)
            elif cross_a_write_b_read and cross_b_write_a_read:
                # Both agents write and read this field — high risk of inconsistency
                # Exclude __init__ from write tracking (it always writes fields)
                a_write_methods = (a_writers - {"__init__"}) & (boundary_a or a_writers)
                b_write_methods = (b_writers - {"__init__"}) & (boundary_b or b_writers)
                if a_write_methods and b_write_methods:
                    conflicts.append(Conflict(
                        conflict_type=ConflictType.STATE,
                        location=f"field: self.{fname}",
                        description=(
                            f"Bidirectional state dependency: both agents read and write "
                            f"self.{fname} across boundary"
                        ),
                        agent_a_detail=f"Written by: {sorted(a_write_methods)}, read by: {sorted(a_readers & (boundary_a or a_readers))}",
                        agent_b_detail=f"Written by: {sorted(b_write_methods)}, read by: {sorted(b_readers & (boundary_b or b_readers))}",
                        severity="high",
                    ))
            # Case 3: cross-boundary write-read with any ops (weaker signal)
            elif (a_all_ops or b_all_ops) and (cross_a_write_b_read or cross_b_write_a_read):
                all_ops = a_all_ops | b_all_ops
                if all_ops & mutating_ops:
                    conflicts.append(Conflict(
                        conflict_type=ConflictType.STATE,
                        location=f"field: self.{fname}",
                        description=(
                            f"Cross-boundary state dependency on self.{fname} with mutations"
                        ),
                        agent_a_detail=f"Operations: {sorted(a_all_ops) if a_all_ops else 'read/write only'}",
                        agent_b_detail=f"Operations: {sorted(b_all_ops) if b_all_ops else 'read/write only'}",
                        severity="low",
                    ))

        return conflicts

    def _detect_return_type_conflicts(
        self, a: ClassAnalysis, b: ClassAnalysis,
        boundary_a: set[str] | None, boundary_b: set[str] | None,
    ) -> list[Conflict]:
        """Detect return type mismatches across agent boundary."""
        conflicts = []

        # For each method in A, check if B calls it and expects a specific type
        for mname, ma in a.methods.items():
            # Skip if both agents have this method (would be duplicate, not conflict)
            if mname in b.methods:
                # Compare return types of same method implemented by both agents
                mb = b.methods[mname]
                rt_a = ma.return_types - {"unknown", "conditional"}
                rt_b = mb.return_types - {"unknown", "conditional"}

                if rt_a and rt_b and rt_a != rt_b:
                    # Filter out var: prefixed types for cleaner comparison
                    clean_a = {t for t in rt_a if not t.startswith("var:")}
                    clean_b = {t for t in rt_b if not t.startswith("var:")}
                    if clean_a and clean_b and clean_a != clean_b:
                        conflicts.append(Conflict(
                            conflict_type=ConflictType.RETURN_TYPE,
                            location=f"method: {mname}",
                            description=f"Different return types for {mname}",
                            agent_a_detail=f"Returns: {sorted(clean_a)}",
                            agent_b_detail=f"Returns: {sorted(clean_b)}",
                            severity="high",
                        ))

        # Check cross-boundary: method in A is called by method in B
        if boundary_a and boundary_b:
            for mname_b, mb in b.methods.items():
                if mname_b not in boundary_b:
                    continue
                for called in mb.calls:
                    if called in a.methods and called in boundary_a:
                        # B calls A's method — check if return type assumptions match
                        ma = a.methods[called]
                        if ma.return_types and "None" in ma.return_types and len(ma.return_types) > 1:
                            conflicts.append(Conflict(
                                conflict_type=ConflictType.RETURN_TYPE,
                                location=f"method: {called} (called by {mname_b})",
                                description=(
                                    f"{mname_b} calls {called} which may return None "
                                    f"in some paths"
                                ),
                                agent_a_detail=f"{called} return types: {sorted(ma.return_types)}",
                                agent_b_detail=f"{mname_b} calls {called}",
                                severity="medium",
                            ))

        return conflicts

    def _detect_protocol_conflicts(
        self, a: ClassAnalysis, b: ClassAnalysis,
        boundary_a: set[str] | None, boundary_b: set[str] | None,
    ) -> list[Conflict]:
        """Detect asymmetric defensive patterns (validation, error handling)."""
        conflicts = []

        if not boundary_a or not boundary_b:
            return conflicts

        # Compare call patterns: if A's methods call validation/helper methods
        # that B's methods don't (or vice versa), that's a protocol conflict
        a_calls_from_boundary = set()
        b_calls_from_boundary = set()

        for mname, mi in a.methods.items():
            if mname in boundary_a:
                a_calls_from_boundary.update(mi.calls)

        for mname, mi in b.methods.items():
            if mname in boundary_b:
                b_calls_from_boundary.update(mi.calls)

        # Helper methods used by one side but not the other
        # Flag if a helper is called by one side but not the other
        # (includes methods that are called but not defined — they may be
        #  expected shared helpers)
        all_known = set(a.methods) | set(b.methods) | a_calls_from_boundary | b_calls_from_boundary

        # Methods called by A but not B
        a_only_calls = a_calls_from_boundary - b_calls_from_boundary
        b_only_calls = b_calls_from_boundary - a_calls_from_boundary

        # Filter to helper/validation-like methods (heuristic)
        validation_hints = {"validate", "check", "verify", "is_valid", "ensure",
                            "assert", "sanitize", "normalize", "clean"}

        for call in a_only_calls:
            if any(hint in call.lower() for hint in validation_hints):
                conflicts.append(Conflict(
                    conflict_type=ConflictType.PROTOCOL,
                    location=f"method: {call}",
                    description=f"Agent A calls {call} but Agent B does not",
                    agent_a_detail=f"Calls {call} from boundary methods",
                    agent_b_detail=f"Does not call {call}",
                    severity="medium",
                ))

        for call in b_only_calls:
            if any(hint in call.lower() for hint in validation_hints):
                conflicts.append(Conflict(
                    conflict_type=ConflictType.PROTOCOL,
                    location=f"method: {call}",
                    description=f"Agent B calls {call} but Agent A does not",
                    agent_a_detail=f"Does not call {call}",
                    agent_b_detail=f"Calls {call} from boundary methods",
                    severity="medium",
                ))

        return conflicts

    def _detect_missing_dependencies(
        self, a: ClassAnalysis, b: ClassAnalysis,
        boundary_a: set[str] | None, boundary_b: set[str] | None,
    ) -> list[Conflict]:
        """Detect calls to methods that don't exist or have wrong expectations."""
        conflicts = []

        if not boundary_a or not boundary_b:
            return conflicts

        # Methods that B calls but A implements (cross-boundary)
        for mname_b, mb in b.methods.items():
            if mname_b not in boundary_b:
                continue
            for called in mb.calls:
                if called in boundary_a and called not in a.methods:
                    conflicts.append(Conflict(
                        conflict_type=ConflictType.MISSING_DEPENDENCY,
                        location=f"method: {called}",
                        description=f"{mname_b} calls {called} but it's not implemented by Agent A",
                        agent_a_detail=f"{called} not found in Agent A's code",
                        agent_b_detail=f"{mname_b} calls self.{called}()",
                        severity="high",
                    ))

        # Same check: A calls B's methods
        for mname_a, ma in a.methods.items():
            if mname_a not in boundary_a:
                continue
            for called in ma.calls:
                if called in boundary_b and called not in b.methods:
                    conflicts.append(Conflict(
                        conflict_type=ConflictType.MISSING_DEPENDENCY,
                        location=f"method: {called}",
                        description=f"{mname_a} calls {called} but it's not implemented by Agent B",
                        agent_a_detail=f"{mname_a} calls self.{called}()",
                        agent_b_detail=f"{called} not found in Agent B's code",
                        severity="high",
                    ))

        return conflicts

    def format_conflicts(self, conflicts: list[Conflict]) -> str:
        """Format conflicts as human-readable text for LLM resolution."""
        if not conflicts:
            return "No semantic conflicts detected."

        lines = [f"Found {len(conflicts)} semantic conflict(s):\n"]
        for i, c in enumerate(conflicts, 1):
            lines.append(f"--- Conflict {i}: {c.conflict_type.value} ---")
            lines.append(f"Location: {c.location}")
            lines.append(f"Description: {c.description}")
            lines.append(f"Agent A: {c.agent_a_detail}")
            lines.append(f"Agent B: {c.agent_b_detail}")
            lines.append(f"Severity: {c.severity}")
            lines.append("")

        return "\n".join(lines)
