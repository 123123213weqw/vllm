# DFlash2 tree verification: GDN correctness oracle

This fork-only prototype is a test fixture for
[vLLM #70057](https://github.com/vllm-project/vllm/issues/70057).
It checks one Qwen-style GDN head in CPU float64 using synthetic projections.
It is not a drafter, verifier backend, or throughput benchmark.

## Boundary for collaboration

The tree builder owns candidate selection and emits topology. To exercise GDN
with a generated tree, adapt its parent indices to topological row order:
row 0 is the anchor (parent `-1`), and every other row follows its parent.
Use only actual rows, excluding padding. Gather the projected inputs and
transformed gates in that same order. The committed prefix state must exclude
the anchor. Verification returns post-row recurrent state and convolution
history. Commit consumes the accepted **row IDs**, including the anchor, after
stop/length trimming; the next token picked by the target is not committed
until it has a forward pass.

The tests compare tree snapshots with independent single-path scoring, perturb a
sibling to detect state leakage, and check the next token's computation after
committing a full or truncated path. Full per-node snapshots keep this reference
simple; they say nothing about the production state layout. Integrations using
TreeWY or another state representation should satisfy the same comparisons.

The open [#64844](https://github.com/vllm-project/vllm/pull/64844) proposes
generic MRV2 tree execution hooks. This fixture neither depends on that PR nor
introduces competing hooks. It does not verify attention masks, KV movement,
full-model greedy equality, CUDA Graph replay, or serving performance.

## Run locally

```sh
uv venv --python 3.14
uv pip install --python .venv/bin/python torch==2.15.0 pytest==9.2.0 numpy==2.5.5
.venv/bin/python -m pytest --noconftest -q benchmarks/dflash2_tree/test_gdn_oracle.py
```

## CPU builder replay

The `replay/real-*.json` files are three selector calls from the L40
Qwen3.5-4B / vLLM 0.34.0 MRV2 pilot reported in #70057. The examples come
from distinct requests and cover a narrow tree and two branching trees.
No prompt, request ID, absolute position, or generated continuation is
included. Token IDs are replaced by per-case integers (consistent within
the case); candidate slot order and raw scores are unchanged.

- `candidate_ids` is `[15, 16]` (draft position, candidate slot).
- `edge_logits` is `[15, 16, 16]` (draft position, previous candidate slot,
  current candidate slot). Apply log-softmax over the last axis for each
  predecessor row. At step 0 read only `edge_logprobs[0][0]`: the anchor
  is the only predecessor.
- `anchor_token_id` is the remapped token at row 0. Its parent is `-1`.
- `expected_slot_paths` contains the CPU reference's 32 ordered paths;
  the first 16 are the 16-node reference. The anchor is the empty path.
  For a non-anchor path `p`, its parent is the earlier row for `p[:-1]`,
  its depth is `len(p)`, and its token is
  `candidate_ids[len(p) - 1][p[-1]]`.

`cpu_reference.py` is the original replay policy (adapted to return heap
pop order rather than a set). Call `best_first(edge_costs(edge_logits), 16)`
with the **raw** logits. It breaks exact cumulative-score ties by
lexicographic slot path. The collaborator's current builder instead uses
depth, child slot, then parent row. These policies can select different
nodes at the budget cutoff, so the synthetic tie test documents the current
reference behavior, not an agreed production contract.

Run both suites with the environment above:

```sh
.venv/bin/python -m pytest --noconftest -q benchmarks/dflash2_tree
```
