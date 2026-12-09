"""Dependency-aware changes to a single, flat educational Python package."""

import ast
from dataclasses import dataclass
from graphlib import CycleError, TopologicalSorter
from types import MappingProxyType


def dependencies(files, package):
    """Track direct sibling imports for a single package, including its initializer."""
    if not package.isidentifier() or any(not name.isidentifier() for name in files):
        raise ValueError("Expected a package and module identifiers")
    graph = {}
    for name, source in files.items():
        edges = set()
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    prefix, _, child = alias.name.partition(".")
                    if prefix == package and child in files:
                        edges.add(child)
            elif isinstance(node, ast.ImportFrom):
                if (node.level == 1 and not node.module) or (
                    not node.level and node.module == package
                ):
                    edges.update(a.name for a in node.names if a.name in files)
                elif node.level == 1 and node.module in files:
                    edges.add(node.module)
                elif (
                    not node.level
                    and node.module
                    and node.module.startswith(package + ".")
                ):
                    child = node.module[len(package) + 1 :]
                    if child in files:
                        edges.add(child)
        graph[name] = tuple(sorted(edges))
    return graph


@dataclass(frozen=True)
class ChangeResult:
    files: dict
    accepted: bool
    reason: str
    affected: tuple


def revise(files, replacements, package, verify):
    """Stage changes in memory. Return a new snapshot only after independent checks."""
    candidate = {**files, **replacements}
    try:
        graph = dependencies(candidate, package)
        order = tuple(TopologicalSorter(graph).static_order())
    except (SyntaxError, CycleError) as error:
        return ChangeResult(dict(files), False, type(error).__name__, ())
    affected = set(replacements)
    for name in order:
        if affected.intersection(graph[name]):
            affected.add(name)
    selected = tuple(name for name in order if name in affected)
    if not verify(MappingProxyType(candidate)):
        return ChangeResult(dict(files), False, "check failed", selected)
    return ChangeResult(candidate, True, "checks passed", selected)
