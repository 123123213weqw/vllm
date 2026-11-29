# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
from pathlib import Path

import pytest

from benchmarks.dflash2_tree.cpu_reference import best_first, edge_costs

FIXTURES = Path(__file__).with_name("replay")


@pytest.mark.parametrize("case", ["real-1", "real-2", "real-3"])
@pytest.mark.parametrize("budget", [16, 32])
def test_reference_replays_real_selector_rows(case, budget):
    replay = json.loads((FIXTURES / f"{case}.json").read_text())
    paths = best_first(edge_costs(replay["edge_logits"]), budget)
    assert paths == [tuple(row) for row in replay["expected_slot_paths"][:budget]]


def test_reference_breaks_exact_ties_by_lexicographic_path():
    logits = [[[0.0, 0.0], [0.0, 0.0]]] * 2
    # There is room for two grandchildren. Lexicographic order picks both
    # under candidate 0; child-slot-first would pick one under each parent.
    assert best_first(edge_costs(logits), 5) == [(), (0,), (1,), (0, 0), (0, 1)]
