"""Shared sample-count and percentage semantics for observed experiments."""
from __future__ import annotations

import math
from numbers import Real


def context_levels(context_type, values, *, positive=False):
    if context_type not in {"count", "percentages"}:
        raise ValueError("context_type must be count or percentages")
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError("context_num must be a nonempty list")
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError("context_num must contain finite numbers")
        if value < 0 or (positive and value == 0):
            raise ValueError("Fine-tune context_num must be positive; use general_yield_prediction for zero samples"
                             if positive else "context_num must be nonnegative")
        if context_type == "count":
            if int(value) != value:
                raise ValueError("count context_num must contain whole numbers")
            value = int(value)
        elif value >= 100:
            raise ValueError("percentage context_num must be in [0, 100)")
        else:
            value = float(value)
        result.append(value)
    if len(set(result)) != len(result):
        raise ValueError("context_num must contain distinct values")
    return result


def configured_context(config, *, validation=False):
    """Read the new schema, retaining historical YAML/checkpoint support."""
    data = config.get("data", {})
    kind = data.get("context_type", "percentages")
    values = data.get("context_num", data.get("context_percentages"))
    if values is None:
        values = [100 * float(x) for x in data["context_ratios"]] if "context_ratios" in data else [0, 5, 10, 20]
    if validation:
        training = config.get("training", {})
        fallback = values if data.get("use_context", True) and data.get("split_method") != "random" else [0]
        values = training.get("validation_context_num", training.get("validation_context_percentages", fallback))
    return kind, context_levels(kind, values)


def context_size(n, value, context_type, minimum=1):
    """Counts are exact; percentages round to the nearest whole experiment."""
    if value == 0:
        return 0
    if context_type == "count":
        return int(value)
    return min(max(1, minimum, round(n * value / 100)), n - 1)
