# day64_tree_speculative_decoding.py
"""
Day 64 — Tree speculative decoding with dynamic draft–verify scheduling (CPU reference).

Problem solved
---------------
This module implements a CPU-only reference simulator for tree-based speculative
decoding. A draft callback proposes a small tree of candidate continuations.
A target callback supplies exact next-token distributions. Verification is
target-first: at each visited node we sample exactly one token from the target
distribution. If it matches a child we descend; otherwise we stop and return
that sampled token as the correction. At a leaf we sample one bonus token.

The emitted sequence therefore follows the target autoregressive law,
conditional on the prefix and the prebuilt tree, up to the finite precision of
float64 categorical sampling (cumulative-sum rounding plus finite-resolution
pseudorandom draws). Draft probabilities only rank candidate nodes; they are
not acceptance ratios.

Input contract
--------------
All weights passed to draft_fn, target_prob_fn, or DraftTree.add_node must be
representable as float64. Weights that overflow float64, or that are positive
but underflow to 0.0 in float64, are rejected with ValueError rather than
silently altered. Target distributions must sum to 1.0 within 1e-8 (checked
with math.fsum for stability); drafts are normalized internally.

Complexity (with justification)
-------------------------------
Let M be the tree node count including root, D max depth, V max callback
support, P original prefix length, B max branching factor, m accepted tokens.

- Tree node storage: O(M).
- Child lookup: expected O(1).
- Path extraction per call: O(D).
- Dense mask: O(M²) allocation and space; O(M² + M·D) time via parent walks.
- Per-parent sorting of draft weights: O(V log V).
- Path materialisation during heap push: O(D) per candidate → O(M·D) total.
- Heap operations: O(log H) each, plus O(D) per lexicographic path comparison;
  worst case O(M log M · D).
- Callback prefix construction: O(P + D) per expanded parent, O(M·(P+D)) total.
- Retained candidate lists: O(M · min(B, V)).
- Heap path storage: O(M·D).
- Verification callback count: exactly m+1 target queries for m accepted
  tokens (one per visited node plus one bonus/correction). This is not a real
  target forward pass; no speedup is claimed.
- Emitted length: m+1, bounded by min(D, M−1)+1.

What this is NOT
----------------
- Not a real transformer / KV-cache implementation.
- The local tree mask is not a complete prefix KV mask; shared earlier prefix
  keys need separate visibility.
- No GPU kernels, no measured latency improvement, no production readiness.
- No EOS semantics; the caller handles stopping.
- No ratio-based rejection sampler; draft probabilities rank candidates only.
- No automatic adaptive controller; scheduling is caller-driven via
  `node_budget` overrides.
- Configuration (max_tree_nodes / max_depth / max_branching / rng) is public
  for inspection; callers must not mutate it after construction.
- Exact candidate ranking at float64 precision boundaries is not guaranteed:
  two mathematically distinct but nearly identical very large weights may
  collapse to the same log-probability. This does not bias target-first
  emission (which does not depend on draft ranking), but can affect
  tie-breaking among near-equal draft candidates.

Reproducibility
---------------
The module is deterministic except for the explicitly supplied numpy Generator
or seed. There is no global RNG. Tree construction consumes no randomness and
is fully determined by the callbacks. Sampling uses the supplied Generator; if
a callback raises after sampling, the RNG may have advanced and the exception
propagates without rolling back a partial committed prefix.
"""

from __future__ import annotations

import heapq
import math
import numbers
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

TARGET_SUM_TOL = 1e-8


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _is_int_not_bool(x: Any) -> bool:
    return isinstance(x, numbers.Integral) and not isinstance(x, bool)


def _validate_token(t: Any, name: str = "token") -> int:
    if not _is_int_not_bool(t):
        raise TypeError(f"{name} must be an integer, got {type(t).__name__}")
    ti = int(t)
    if ti < 0:
        raise ValueError(f"{name} must be nonnegative, got {ti}")
    return ti


def _validate_weight(w: Any, name: str = "weight") -> float:
    if isinstance(w, bool) or not isinstance(w, numbers.Real):
        raise TypeError(f"{name} must be a real number, got {type(w).__name__}")
    try:
        wf = float(w)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} is not representable as float64: {w!r}") from exc
    if not math.isfinite(wf) or wf < 0:
        raise ValueError(f"{name} must be finite and nonnegative, got {w!r}")
    # Reject positive inputs that silently underflow to 0.0 in float64:
    # a positive weight collapsing to zero would alter normalization.
    if wf == 0.0 and w != 0:
        raise ValueError(f"{name} is positive but underflows to 0.0 in float64: {w!r}")
    return wf


def _validate_weight_map(mapping: Any, name: str) -> dict[int, float]:
    """Validate and return a *defensive copy* of a mapping of token -> weight."""
    if not isinstance(mapping, Mapping):
        raise TypeError(f"{name} must be a mapping, got {type(mapping).__name__}")
    out: dict[int, float] = {}
    for k, v in mapping.items():
        tok = _validate_token(k, f"{name} token")
        wt = _validate_weight(v, f"{name} weight")
        out[tok] = wt
    if not out:
        raise ValueError(f"{name} must be nonempty")
    return out


def _validate_target_distribution(mapping: Any) -> dict[int, float]:
    d = _validate_weight_map(mapping, "target distribution")
    # math.fsum is used so that summation order (and therefore mapping order)
    # cannot change the total through floating-point non-associativity.
    total = math.fsum(d.values())
    if not math.isclose(total, 1.0, abs_tol=TARGET_SUM_TOL):
        raise ValueError(
            f"target distribution must sum to 1 within {TARGET_SUM_TOL}, got {total}"
        )
    if total != 1.0:
        d = {k: v / total for k, v in d.items()}
    return d


def _log_normalize(weights: Mapping[int, float]) -> dict[int, float]:
    """Return log-normalized probabilities from strictly positive weights.

    Uses max-log-sum-exp so that {a: 1e308, b: 1e308} does not overflow and
    {a: 5e-324, b: 1e308} does not underflow the small weight before the
    logarithm. Division is done once in log space; the resulting values are
    true log-probabilities.

    Finite-precision caveat: because weights are converted to float64 before
    taking logarithms, two mathematically distinct but nearly identical very
    large weights (e.g. 1e308 and 1.0000000000000002e308) may collapse to the
    same log value. Candidate ranking is therefore mathematically exact only
    up to float64 logarithm resolution at the input magnitudes involved. This
    is a documented limitation, not a correctness defect for the target-first
    emission law (which does not depend on draft ranking).
    """
    if not weights:
        raise ValueError("cannot normalize empty weights")
    log_w = {tok: math.log(w) for tok, w in weights.items()}
    max_log = max(log_w.values())
    shifted_sum = math.fsum(math.exp(v - max_log) for v in log_w.values())
    log_total = max_log + math.log(shifted_sum)
    return {tok: v - log_total for tok, v in log_w.items()}


def _sample_categorical(rng: np.random.Generator, dist: Mapping[int, float]) -> int:
    """Exact categorical sample using sorted token order.

    Zero-mass tokens are excluded from the sampling support, so the fallback
    (used when cumulative float rounding leaves u >= sum of positive probs)
    always returns the last positive-mass token, never a zero-probability one.

    The summation of positive probabilities uses math.fsum so that mapping
    order and insertion order do not affect the total through floating-point
    non-associativity.
    """
    tokens = sorted(t for t, w in dist.items() if w > 0.0)
    if not tokens:
        raise ValueError("cannot sample from zero-mass distribution")
    probs = [dist[t] for t in tokens]
    total = math.fsum(probs)
    probs = [p / total for p in probs]
    u = rng.random()
    cum = 0.0
    for t, p in zip(tokens, probs):
        cum += p
        if u < cum:
            return t
    return tokens[-1]


# ---------------------------------------------------------------------------
# Draft tree
# ---------------------------------------------------------------------------


@dataclass
class _Node:
    id: int
    parent_id: int | None
    token: int
    prob: float
    depth: int
    cumulative_log_prob: float = 0.0
    children: list[int] = field(default_factory=list)


class DraftTree:
    """Local per-step draft token tree. Root represents the existing prefix."""

    def __init__(self, root_token: int):
        self._root_token = _validate_token(root_token, "root_token")
        self._nodes: list[_Node] = [
            _Node(
                id=0,
                parent_id=None,
                token=self._root_token,
                prob=1.0,
                depth=0,
                cumulative_log_prob=0.0,
            )
        ]
        self._child_token_map: dict[int, dict[int, int]] = {0: {}}

    @property
    def root_id(self) -> int:
        return 0

    @property
    def root_token(self) -> int:
        return self._root_token

    @property
    def node_count(self) -> int:
        return len(self._nodes)

    def add_node(self, parent_id: int, token: int, prob: float) -> int:
        """Insert a child node. Public API requires 0 < prob <= 1.

        The internal scheduler uses ``_add_node_internal`` instead, which
        bypasses the ``prob > 0`` check so extreme-tiny log-space weights
        (which round to 0.0 in float64) can still be inserted for ranking.

        ``prob`` must be representable as float64; positive values that
        underflow to 0.0 and values that overflow float64 are rejected.
        """
        if (
            not _is_int_not_bool(parent_id)
            or parent_id < 0
            or parent_id >= len(self._nodes)
        ):
            raise ValueError(f"invalid parent_id {parent_id!r}")
        tok = _validate_token(token, "token")
        wt = _validate_weight(prob, "prob")
        if wt <= 0.0:
            raise ValueError("zero-weight children must be omitted")
        if wt > 1.0:
            raise ValueError(f"prob must be <= 1, got {wt}")
        return self._insert_node(parent_id, tok, wt, log_prob=None)

    def _insert_node(
        self,
        parent_id: int,
        token: int,
        prob: float,
        log_prob: float | None,
    ) -> int:
        """Internal insertion used by both `add_node` and the scheduler."""
        parent = self._nodes[parent_id]
        if token in self._child_token_map[parent_id]:
            raise ValueError(
                f"duplicate sibling token {token} under parent {parent_id}"
            )
        new_id = len(self._nodes)
        node = _Node(
            id=new_id,
            parent_id=parent_id,
            token=token,
            prob=prob,
            depth=parent.depth + 1,
            cumulative_log_prob=log_prob if log_prob is not None else 0.0,
        )
        self._nodes.append(node)
        parent.children.append(new_id)
        self._child_token_map[parent_id][token] = new_id
        self._child_token_map[new_id] = {}
        return new_id

    def _add_node_internal(
        self,
        parent_id: int,
        token: int,
        prob: float,
        log_prob: float,
    ) -> int:
        """Scheduler-only insertion.

        Differs from `add_node` in two ways:
        - permits prob == 0.0 for extreme tiny weights (used only for display;
          ranking uses log_prob)
        - always sets cumulative_log_prob atomically
        """
        if prob > 1.0:
            raise ValueError(f"internal prob must be <= 1, got {prob}")
        return self._insert_node(parent_id, token, prob, log_prob)

    def _check_node_id(self, node_id: int) -> None:
        if not _is_int_not_bool(node_id) or node_id < 0 or node_id >= len(self._nodes):
            raise ValueError(f"unknown node id {node_id!r}")

    def get_depth(self, node_id: int) -> int:
        self._check_node_id(node_id)
        return self._nodes[node_id].depth

    def get_token(self, node_id: int) -> int:
        self._check_node_id(node_id)
        return self._nodes[node_id].token

    def get_children(self, node_id: int) -> list[int]:
        self._check_node_id(node_id)
        return list(self._nodes[node_id].children)

    def has_children(self, node_id: int) -> bool:
        self._check_node_id(node_id)
        return len(self._nodes[node_id].children) > 0

    def get_child_by_token(self, parent_id: int, token: int) -> int | None:
        self._check_node_id(parent_id)
        tok = _validate_token(token, "token")
        return self._child_token_map[parent_id].get(tok)

    def get_path(self, node_id: int) -> list[int]:
        """Candidate tokens from root's child to node, excluding the root token."""
        self._check_node_id(node_id)
        path: list[int] = []
        cur: int | None = node_id
        while cur != self.root_id:
            node = self._nodes[cur]
            path.append(node.token)
            parent = node.parent_id
            # Tree invariant: every non-root node has a parent (enforced by
            # construction). Assert explicitly rather than suppress the type.
            assert parent is not None, f"internal corruption: node {cur} has no parent"
            cur = parent
        path.reverse()
        return path

    def build_attention_mask(self) -> np.ndarray:
        """Local tree mask: 0 for self/ancestors, -inf elsewhere."""
        m = len(self._nodes)
        mask = np.full((m, m), -np.inf, dtype=np.float64)
        for i in range(m):
            cur: int | None = i
            while cur is not None:
                mask[i, cur] = 0.0
                cur = self._nodes[cur].parent_id
        return mask

    def snapshot(self) -> tuple[dict[str, Any], ...]:
        """Defensive inspection snapshot: returns a fresh tuple of fresh dicts.

        Modifying the returned structures does not affect the tree.
        """
        return tuple(
            {
                "id": n.id,
                "parent_id": n.parent_id,
                "token": n.token,
                "prob": n.prob,
                "depth": n.depth,
            }
            for n in self._nodes
        )


# ---------------------------------------------------------------------------
# Tree speculative decoder
# ---------------------------------------------------------------------------


class TreeSpeculativeDecoder:
    """Target-first tree speculative decoder with caller-driven dynamic budget.

    Configuration (max_tree_nodes / max_depth / max_branching / rng) is set at
    construction and must not be mutated afterwards.
    """

    def __init__(
        self,
        draft_fn: Callable[[list[int]], Mapping[int, float]],
        target_prob_fn: Callable[[list[int]], Mapping[int, float]],
        max_tree_nodes: int = 8,
        max_depth: int = 2,
        max_branching: int = 2,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
    ):
        if not callable(draft_fn):
            raise TypeError("draft_fn must be callable")
        if not callable(target_prob_fn):
            raise TypeError("target_prob_fn must be callable")
        if rng is not None and seed is not None:
            raise ValueError("provide exactly one of rng or seed")
        if rng is None and seed is None:
            raise ValueError("must provide rng or seed")
        if rng is not None and not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a numpy.random.Generator")
        if seed is not None:
            if not _is_int_not_bool(seed):
                raise TypeError("seed must be an integer")
            rng = np.random.default_rng(int(seed))

        self.draft_fn = draft_fn
        self.target_prob_fn = target_prob_fn
        self.max_tree_nodes = self._validate_int(max_tree_nodes, "max_tree_nodes", 1)
        self.max_depth = self._validate_int(max_depth, "max_depth", 0)
        self.max_branching = self._validate_int(max_branching, "max_branching", 1)
        self.rng = rng

    @staticmethod
    def _validate_int(x: Any, name: str, min_val: int) -> int:
        if not _is_int_not_bool(x):
            raise TypeError(f"{name} must be an integer, got {type(x).__name__}")
        xi = int(x)
        if xi < min_val:
            raise ValueError(f"{name} must be >= {min_val}, got {xi}")
        return xi

    def _validate_prefix(self, prefix_tokens: Sequence[int]) -> list[int]:
        if isinstance(prefix_tokens, (str, bytes)) or not isinstance(
            prefix_tokens, Sequence
        ):
            raise TypeError("prefix_tokens must be a sequence of integers")
        prefix = list(prefix_tokens)
        if not prefix:
            raise ValueError("prefix_tokens must be nonempty")
        return [_validate_token(t, "prefix token") for t in prefix]

    def _validate_node_budget(self, node_budget: Any) -> int:
        if not _is_int_not_bool(node_budget):
            raise TypeError("node_budget must be an integer")
        nb = int(node_budget)
        if nb < 1 or nb > self.max_tree_nodes:
            raise ValueError(
                f"node_budget must be in [1, {self.max_tree_nodes}], got {nb}"
            )
        return nb

    def step(
        self,
        prefix_tokens: Sequence[int],
        node_budget: int | None = None,
    ) -> tuple[list[int], int]:
        original_prefix = self._validate_prefix(prefix_tokens)
        budget = (
            self.max_tree_nodes
            if node_budget is None
            else self._validate_node_budget(node_budget)
        )
        tree = self._build_tree(original_prefix, budget)
        return self._verify_target_first(tree, original_prefix)

    # ------------------------------------------------------------------
    # Tree construction (deterministic, no RNG consumed)
    # ------------------------------------------------------------------
    def _build_tree(self, original_prefix: list[int], budget: int) -> DraftTree:
        tree = DraftTree(root_token=original_prefix[-1])
        if budget == 1:
            return tree

        heap: list[tuple[float, tuple[int, ...], int, int, float, float]] = []
        child_iters: dict[int, tuple[list[tuple[int, float, float]], int]] = {}

        def push_next_candidate(parent_id: int) -> None:
            candidates, idx = child_iters[parent_id]
            if idx >= len(candidates):
                return
            tok, local_log_prob, local_prob = candidates[idx]
            child_iters[parent_id] = (candidates, idx + 1)
            parent_node = tree._nodes[parent_id]
            cum_log = parent_node.cumulative_log_prob + local_log_prob
            path = tree.get_path(parent_id) + [tok]
            path_tuple = tuple(path)
            heapq.heappush(
                heap, (-cum_log, path_tuple, tok, parent_id, local_prob, cum_log)
            )

        def init_children(parent_id: int) -> None:
            if parent_id in child_iters:
                return
            parent_depth = tree.get_depth(parent_id)
            if parent_depth >= self.max_depth:
                child_iters[parent_id] = ([], 0)
                return
            parent_path = tree.get_path(parent_id)
            context = original_prefix + parent_path
            raw_map = _validate_weight_map(
                self.draft_fn(list(context)), "draft distribution"
            )
            positive = {k: v for k, v in raw_map.items() if v > 0.0}
            if not positive:
                raise ValueError("draft distribution has no positive mass")
            log_norm = _log_normalize(positive)
            items = sorted(log_norm.items(), key=lambda kv: (-kv[1], kv[0]))[
                : self.max_branching
            ]
            # math.exp returns 0.0 (not an error) on underflow, so no
            # separate threshold is needed and subnormals are preserved.
            candidates = [(tok, lp, math.exp(lp)) for tok, lp in items]
            child_iters[parent_id] = (candidates, 0)
            push_next_candidate(parent_id)

        init_children(tree.root_id)
        while heap and tree.node_count < budget:
            _, _, tok, parent_id, local_prob, cum_log = heapq.heappop(heap)
            if len(tree._nodes[parent_id].children) >= self.max_branching:
                continue
            new_id = tree._add_node_internal(parent_id, tok, local_prob, cum_log)
            if tree.node_count < budget:
                push_next_candidate(parent_id)
                init_children(new_id)
        return tree

    # ------------------------------------------------------------------
    # Target-first verification
    # ------------------------------------------------------------------
    def _verify_target_first(
        self, tree: DraftTree, original_prefix: list[int]
    ) -> tuple[list[int], int]:
        accepted: list[int] = []
        current_node = tree.root_id
        current_context = list(original_prefix)

        while True:
            target_map = self.target_prob_fn(list(current_context))
            target_dist = _validate_target_distribution(target_map)
            if tree.has_children(current_node):
                z = _sample_categorical(self.rng, target_dist)
                child_id = tree.get_child_by_token(current_node, z)
                if child_id is not None:
                    accepted.append(z)
                    current_node = child_id
                    current_context.append(z)
                    continue
                return accepted, z
            bonus = _sample_categorical(self.rng, target_dist)
            return accepted, bonus
