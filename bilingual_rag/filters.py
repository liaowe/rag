"""Metadata filter evaluation shared by the vector stores.

Implements the subset of Chroma's ``where`` syntax the project uses:
equality, ``$eq / $ne / $in / $nin`` and ``$and / $or``.

`where` 过滤（`source`/`lang`/`$in`/`$and`/`$or`），含 `sources_in_where` 兜底

5、检索编排：where 过滤
6、检索增强：文件筛选兜底
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Set


def sources_in_where(where: Dict[str, Any] | None) -> Optional[Set[str]]:
    """Extract the set of allowed ``source`` values from a where clause.

    Returns ``None`` when the clause does not constrain ``source`` at all (meaning
    "all files").  The engine uses this to keep auxiliary scans (timeline evidence,
    neighbour context) inside the file filter the user selected in the UI.
    """
    if not where:
        return None
    if "source" in where:
        condition = where["source"]
        if isinstance(condition, str):
            return {condition}
        if isinstance(condition, dict):
            if "$in" in condition:
                return {str(item) for item in condition["$in"]}
            if "$eq" in condition:
                return {str(condition["$eq"])}
        return None
    for operator in ("$and", "$or"):
        if operator in where and isinstance(where[operator], list):
            sets = [sources_in_where(sub) for sub in where[operator]]
            sets = [item for item in sets if item is not None]
            if not sets:
                return None
            if operator == "$and":
                allowed = sets[0]
                for item in sets[1:]:
                    allowed &= item
                return allowed
            allowed = set()
            for item in sets:
                allowed |= item
            return allowed
    return None


def matches_where(metadata: Dict[str, Any], where: Dict[str, Any] | None) -> bool:
    if not where:
        return True
    for key, condition in where.items():
        if key == "$and":
            if not all(matches_where(metadata, sub) for sub in condition):
                return False
            continue
        if key == "$or":
            if not any(matches_where(metadata, sub) for sub in condition):
                return False
            continue
        value = metadata.get(key)
        if isinstance(condition, dict):
            for operator, operand in condition.items():
                if operator == "$eq" and value != operand:
                    return False
                if operator == "$ne" and value == operand:
                    return False
                if operator == "$in" and value not in operand:
                    return False
                if operator == "$nin" and value in operand:
                    return False
        elif value != condition:
            return False
    return True
