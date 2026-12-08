"""Convert positive per-live-weight pruning priorities to exact bounded counts."""

from collections import defaultdict
from fractions import Fraction
import math


def project_target_sparsities(proposed, modules, target, bounds):
    """Project cumulative rates by weighted squared distance, then round counts exactly."""
    if not isinstance(proposed, dict) or proposed.keys() != modules.keys():
        raise ValueError("Return one proposed cumulative sparsity for every target module.")
    lower, upper = map(lambda value: Fraction(str(value)), bounds)
    if not 0 <= lower <= upper <= 1:
        raise ValueError("Require cumulative bounds within [0, 1].")
    limits, rates, sizes = {}, {}, {}
    changes = defaultdict(int)
    for name, info in modules.items():
        proposed_rate = proposed[name]
        if type(proposed_rate) not in (int, float) or not 0 <= proposed_rate <= 1:
            raise ValueError(f"{name}: proposed sparsity must be a finite fraction within [0, 1].")
        size, old = info["weight_count"], info["parent_pruned"]
        if type(size) is not int or size <= 0 or type(old) is not int or not 0 <= old <= size:
            raise ValueError(f"{name}: invalid parent weight counts.")
        low = max(old, math.ceil(lower * size))
        high = max(old, math.floor(upper * size))
        if low > high:
            raise ValueError(f"{name}: no integer count fits its bounds.")
        rate = Fraction(str(proposed_rate))
        limits[name], rates[name], sizes[name] = (low, high), rate, size
        if low < high:
            changes[Fraction(low, size) - rate] += size
            changes[Fraction(high, size) - rate] -= size

    low_total = sum(low for low, _ in limits.values())
    high_total = sum(high for _, high in limits.values())
    if type(target) is not int or not low_total <= target <= high_total:
        raise ValueError(f"Target {target} is outside the feasible integer interval [{low_total}, {high_total}].")
    if target in (low_total, high_total):
        extreme = int(target == high_total)
        counts = {name: interval[extreme] for name, interval in limits.items()}
    else:
        points = sorted(changes)
        offset, slope, total = points[0], 0, Fraction(low_total)
        for point in points:
            next_total = total + slope * (point - offset)
            if next_total >= target:
                offset += (target - total) / slope
                break
            total, offset, slope = next_total, point, slope + changes[point]
        exact = {name: min(high, max(low, sizes[name] * (rates[name] + offset)))
                 for name, (low, high) in limits.items()}
        counts = {name: math.floor(value) for name, value in exact.items()}
        ranked = sorted((name for name in exact if exact[name] > counts[name]),
                        key=lambda name: (counts[name] - exact[name], name))
        remainder = target - sum(counts.values())
        if not 0 <= remainder <= len(ranked):
            raise RuntimeError("Could not round projected sparsities to the exact target.")
        for name in ranked[:remainder]:
            counts[name] += 1
    return counts, {
        "proposed_sparsities": proposed,
        "executed_sparsities": {name: counts[name] / sizes[name] for name in counts},
        "at_lower_bound": [name for name, (low, _) in limits.items() if counts[name] == low],
        "at_upper_bound": [name for name, (_, high) in limits.items() if counts[name] == high],
        "bounds": [float(lower), float(upper)],
    }


def bounded_counts(priorities, modules, target, rate):
    if not isinstance(priorities, dict) or priorities.keys() != modules.keys():
        raise ValueError("Return priority with one positive finite number for every module.")
    center = Fraction(str(rate))
    radius = Fraction(1, 10)
    limits = max(Fraction(0), center - radius), min(Fraction(1), center + radius)
    bounds, slopes, parent = {}, {}, {}
    changes = defaultdict(Fraction)
    for name, info in modules.items():
        value = priorities[name]
        if type(value) not in (int, float) or not 0 < value < math.inf:
            raise ValueError(f"{name}: priority must be a positive finite number.")
        size, old = info["weight_count"], info["parent_pruned"]
        low = max(old, math.ceil(size * limits[0]))
        high = max(old, math.floor(size * limits[1]))
        if low > high:
            raise ValueError(f"{name}: the module has no attainable integer count inside the bounds.")
        bounds[name] = (low, high)
        parent[name] = old
        slope = (size - old) * Fraction(value)
        slopes[name] = slope
        if low < high:
            changes[(low - old) / slope] += slope
            changes[(high - old) / slope] -= slope

    low_total = sum(low for low, _ in bounds.values())
    high_total = sum(high for _, high in bounds.values())
    if not low_total <= target <= high_total:
        raise ValueError(f"Target {target} is outside the feasible bounded interval [{low_total}, {high_total}].")

    # Each unclipped count is old + multiplier * priority * live. Sweep the
    # exact breakpoints where a module enters or leaves this linear region.
    total, slope, multiplier = Fraction(low_total), Fraction(0), Fraction(0)
    if target != low_total:
        for point, change in sorted(changes.items()):
            next_total = total + slope * (point - multiplier)
            if next_total >= target:
                multiplier += (target - total) / slope
                break
            total, multiplier = next_total, point
            slope += change
    proposed = {name: min(high, max(low, parent[name] + multiplier * slopes[name]))
                for name, (low, high) in bounds.items()}
    counts = {name: math.floor(value) for name, value in proposed.items()}
    ranked = sorted((name for name in counts if proposed[name] > counts[name]),
                    key=lambda name: (counts[name] - proposed[name], name))
    remainder = target - sum(counts.values())
    if not 0 <= remainder <= len(ranked):
        raise RuntimeError("The exact bounded budget could not be rounded.")
    for name in ranked[:remainder]:
        counts[name] += 1
    report = {
        "method": "bounded_priority_weighted_live",
        "priorities": priorities,
        "cumulative_rate_bounds": [float(value) for value in limits],
        "at_lower_bound": [name for name, (low, _) in bounds.items() if counts[name] == low],
        "at_upper_bound": [name for name, (_, high) in bounds.items() if counts[name] == high],
        "module_sparsities": {name: counts[name] / info["weight_count"] for name, info in modules.items()},
    }
    return counts, report
