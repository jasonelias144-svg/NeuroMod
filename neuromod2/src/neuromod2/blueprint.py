"""Declarative recursive offices with replaceable named occupants."""

from .routing import Assembly, Office


def assemble(spec, occupants, memory):
    """Resolve a JSON tree using an explicit registry of local model instances."""
    names = set()

    def build(node):
        name = node["name"]
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("office names must be distinct nonempty strings")
        names.add(name)
        if set(node) == {"name", "occupant"}:
            return Office(name, occupants[node["occupant"]])
        if set(node) == {"name", "children"} and isinstance(node["children"], list):
            return Assembly(name, [build(child) for child in node["children"]], memory)
        raise ValueError("each blueprint node specifies an occupant or children")

    return build(spec)


def compare_and_promote(memory, key, candidate, occupants, cases):
    """Evaluate against a common snapshot; activate only on strict improvement."""
    from .storage import Memory

    incumbent = memory.get("active-blueprints", key)
    if incumbent is None:
        raise KeyError(key)
    cases = tuple(cases)
    if not cases:
        raise ValueError("at least one labeled case is required")

    def evaluate(spec):
        with Memory(":memory:") as isolated:
            memory.db.backup(isolated.db)
            system = assemble(spec, occupants, isolated)
            successes = 0
            for features, expected in cases:
                reply = system.invoke(
                    features, lambda value, expected=expected: value == expected
                )
                successes += reply.status == "ok"
            return successes

    before, after = evaluate(incumbent), evaluate(candidate)
    if after > before:
        # Refuse to overwrite an intervening promotion.
        import json

        with memory.db:
            changed = memory.db.execute(
                """
                UPDATE scratchpad SET value_json=? WHERE ref='active-blueprints'
                  AND key=? AND value_json=?
            """,
                (json.dumps(candidate), key, json.dumps(incumbent)),
            )
            if changed.rowcount != 1:
                raise RuntimeError("incumbent changed during evaluation")
    return before, after
