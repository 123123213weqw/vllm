# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Offline CPU reference for best-first search on DFlash2 selector logits."""

import heapq
import math
from collections.abc import Sequence

Path = tuple[int, ...]
Lattice = Sequence[Sequence[Sequence[float]]]


def edge_costs(edge_logits: Lattice) -> list[list[list[float]]]:
    """Compute negative log-softmax over child slots for each parent row."""
    costs = []
    for step in edge_logits:
        rows = []
        for row in step:
            peak = max(row)
            log_z = math.log(math.fsum(math.exp(x - peak) for x in row))
            rows.append([log_z + (peak - x) for x in row])
        costs.append(rows)
    return costs


def best_first(costs: Lattice, budget: int) -> list[Path]:
    """Return candidate-slot paths in verification row order, anchor first.

    A path of length d names one slot at each of the first d draft positions.
    The budget includes the anchor (the empty path). On exact cumulative-cost
    ties, the original replay reference uses lexicographic slot-path order.
    """
    if budget < 1:
        raise ValueError("budget must include the anchor")
    paths: list[Path] = [()]
    if not costs:
        return paths

    heap = [(edge, (child,)) for child, edge in enumerate(costs[0][0])]
    heapq.heapify(heap)
    while heap and len(paths) < budget:
        cost, path = heapq.heappop(heap)
        paths.append(path)
        depth = len(path)
        if depth < len(costs):
            for child, edge in enumerate(costs[depth][path[-1]]):
                heapq.heappush(heap, (cost + edge, (*path, child)))
    return paths
