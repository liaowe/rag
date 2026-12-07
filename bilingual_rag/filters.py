"""Metadata filter evaluation shared by the vector stores.

Implements the subset of Chroma's ``where`` syntax the project uses:
equality, ``$eq / $ne / $in / $nin`` and ``$and / $or``.
"""

from __future__ import annotations

from typing import Any, Dict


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
