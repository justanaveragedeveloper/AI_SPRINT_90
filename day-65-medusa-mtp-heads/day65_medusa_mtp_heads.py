"""Day 65 — Medusa / Multi-Token Prediction Heads & Parallel Draft Verification.

Problem this solves
-------------------
CPU NumPy reference for two primitives used in Medusa-style speculative
decoding:

  1. ``MedusaHeadBank`` — K independent linear offset heads projecting a
     base hidden state ``h_t in R^d`` to K offset distributions
     ``q_k(v | h_t) = softmax(W_k @ h_t)`` over a vocab V.  These are
     *independent offset predictors*, NOT autoregressive conditionals
     ``p(v | prefix, c_1, ..., c_{k-1})``.

  2. ``MedusaSpeculativeEngine`` — turns per-step head distributions into
     a ranked set of complete K-token candidate paths, commits the
     longest verified contiguous prefix plus one bonus token, and exposes
     a compact prefix-trie + additive ancestry-mask helper.

Complexity (argued, not asserted)
---------------------------------
``MedusaHeadBank``
  - Weights: O(K V d) float64 storage (K independent (V, d) slices).
  - ``predict_distributions``: one ``W @ h`` mat-vec is O(K V d).
    NumPy may dispatch to BLAS; we make no stronger guarantee than
    "one NumPy array operation".  The softmax normalisation is
    vectorised.  The only Python loop over K copies each row into an
    independent array so callers cannot alias internal state.
  - Softmax: O(K V).

``MedusaSpeculativeEngine.step``
  - Head callback: exactly 1 call.
  - Per-head ranking: O(K V log V) for dense mappings (or sum over actual
    positive-mass support sizes).
  - Best-first enumeration: exactly C pops and at most ``(C-1)*K`` heap
    pushes.  Constructing each neighbour tuple and recomputing its score
    is O(K); heap comparison is O(K) on the index tuple.  Time
    O(C K^2 (1 + log(C K))).  Auxiliary storage is O(C K^2): the visited
    set stores O(C K) index tuples of length K, plus O(C K) for retained
    token tuples.  The single popped index tuple in flight is O(K).
  - Verification: C callbacks (one per retained path) plus O(C(P+K))
    defensive copies for prefix length P.
  - Trie (built only by the public helper, NOT inside ``step``):
    O(C K) expected dict work, O(M) storage with M <= 1 + C K.
  - Ancestry mask: O(M^2) init, O(M K) ancestor walks (depth <= K),
    O(M^2) storage.  *Not* built by ``step`` because the verifier
    callback contract does not consume it.

Tie-breaking  (SPECIFICATION AMENDMENT — revision 3)
----------------------------------------------------
Per-head ranking is deterministic: descending probability, then ascending
token.  Complete-path ranking is deterministic: descending score
``sum(log p_k)``, then ascending **index tuple** (the tuple of per-head
support indices).  The original specification required a lexicographic
token-tuple tie-break; that rule is formally AMENDED here to index-tuple
tie-breaking because the token-tuple rule cannot be made both bounded and
correct in the presence of float64-equal scores that arise from distinct
exact-arithmetic values (see the revision-2 counterexample).  The index
tuple is a linear extension of the best-first generation order, so the
engine pops exactly C candidates and pushes at most ``(C-1)*K`` heap
entries.  The two orders may disagree for equal joint scores even
without floating-point rounding.  Conditional greedy equivalence
is unaffected.

What this is NOT
----------------
  - Not a trained Medusa model.  Heads are randomly initialised linear
    projections (identity phi, no residual block, no bias).  Their
    log-sum is a *ranking heuristic*, not a calibrated joint likelihood.
  - Not a reproduction of every MTP architecture variant.
  - No batched target forward, no KV-cache commit, no GPU kernels, no
    throughput / latency benchmarks, no stochastic or residual sampling.
  - The local ancestry mask omits external prefix KV columns; a real
    transformer would also need prefix visibility, depth-based position
    IDs, shifted target logits, and cache management.  Do not treat the
    mask as what the path callback consumes — it does not.

Reproducibility
---------------
``MedusaHeadBank`` is deterministic given its seed: it uses a local
``np.random.Generator`` (PCG64) and never touches the global NumPy RNG.
Same seed -> same weights -> same distributions.  For ``vocab_size > 1``
different seeds produce different weight matrices and, on a nonzero
hidden input, differing distributions with probability ~1.  For the
degenerate ``vocab_size == 1`` case every head produces ``[1.0]``
regardless of seed; the "different seeds differ" property is NOT
asserted there.

``MedusaSpeculativeEngine`` performs no randomness at all; no seed
handling is required.  It uses only sorted iteration and deterministic
tie-breaking (descending score then ascending index tuple; within a
head, descending probability then ascending token).

Node-ID ordering in ``build_prefix_trie``: nodes are appended in DFS
first-seen order.  For ``paths=[(2,5),(2,6),(3,5)]`` the node order is
``[root, (2,), (2,5), (2,6), (3,), (3,5)]``.  The contract only requires
"stable node IDs, parent before child"; both DFS and BFS satisfy that.
Tests must therefore not assume BFS ordering.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

import numpy as np

__all__ = [
    "MedusaHeadBank",
    "MedusaSpeculativeEngine",
    "PrefixTrie",
    "build_ancestry_mask",
    "build_prefix_trie",
]

_DIST_SUM_ATOL = 1e-12


def _is_bool(x: Any) -> bool:
    return isinstance(x, (bool, np.bool_))


def _as_positive_int(x: Any, name: str) -> int:
    if _is_bool(x):
        raise TypeError(f"{name} must be a positive integer, not bool")
    if isinstance(x, (int, np.integer)):
        v = int(x)
        if v <= 0:
            raise ValueError(f"{name} must be positive, got {v}")
        return v
    raise TypeError(f"{name} must be a positive integer, got {type(x).__name__}")


def _as_nonnegative_int(x: Any, name: str) -> int:
    if _is_bool(x):
        raise TypeError(f"{name} must be a non-negative integer, not bool")
    if isinstance(x, (int, np.integer)):
        v = int(x)
        if v < 0:
            raise ValueError(f"{name} must be non-negative, got {v}")
        return v
    raise TypeError(f"{name} must be a non-negative integer, got {type(x).__name__}")


def _as_seed(seed: Any) -> int:
    if _is_bool(seed):
        raise TypeError("seed must be an integer, not bool")
    if not isinstance(seed, (int, np.integer)):
        raise TypeError(f"seed must be an integer, got {type(seed).__name__}")
    s = int(seed)
    if s < 0:
        raise ValueError(f"seed must be non-negative, got {s}")
    return s


def _as_real_scalar(x: Any, name: str) -> float:
    """Reject bool, str/bytes, ndarray and other non-real-scalar types."""
    if _is_bool(x):
        raise TypeError(f"{name} must not be bool")
    if isinstance(x, (str, bytes, np.ndarray)):
        raise TypeError(f"{name} must be a real number, got {type(x).__name__}")
    if not isinstance(x, (int, float, np.floating, np.integer)):
        raise TypeError(f"{name} must be a real number, got {type(x).__name__}")
    try:
        return float(x)
    except OverflowError as e:
        raise ValueError(f"{name} exceeds float64 range: {x!r}") from e


class MedusaHeadBank:
    """K independent linear offset heads: ``q_k(v | h_t) = softmax(W_k @ h_t)``.

    Design choices
    --------------
    * Chose tuple-of-arrays over a single 2D array for the return value
      because each head is a conceptually independent distribution and
      because returning copies guarantees the caller cannot alias
      internal state.  Matters when the caller mutates the output.

    * Chose one ``W @ h`` mat-vec over a Python loop over heads because
      it is a single NumPy array operation.  Matters when K is large.

    * Chose per-head max subtraction (numerically stable softmax) over
      a naive ``exp`` because finite logits can still overflow to inf.
      Since at least one logit per head is the max, ``exp(0) = 1`` and
      the denominator is >= 1, so no epsilon perturbation is needed.

    * Chose ``1 / sqrt(d)`` weight scale over unit-variance weights
      because it keeps logits O(1) for standard-normal hidden inputs,
      avoiding routine softmax saturation without introducing a bias
      (which would break the zero-hidden -> uniform invariant).

    * Chose no bias over a bias because a bias would make zero hidden
      produce a non-uniform distribution, breaking a fundamental
      sanity invariant of the offset heads.
    """

    def __init__(
        self, d_model: int, vocab_size: int, num_heads: int, seed: int
    ) -> None:
        self._d_model = _as_positive_int(d_model, "d_model")
        self._vocab_size = _as_positive_int(vocab_size, "vocab_size")
        self._num_heads = _as_positive_int(num_heads, "num_heads")
        self._seed = _as_seed(seed)

        rng = np.random.default_rng(self._seed)
        scale = 1.0 / math.sqrt(self._d_model)
        self._W: np.ndarray = (
            rng.standard_normal((self._num_heads, self._vocab_size, self._d_model))
            * scale
        ).astype(np.float64, copy=False)

    @property
    def d_model(self) -> int:
        return self._d_model

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def num_heads(self) -> int:
        return self._num_heads

    def predict_distributions(
        self, hidden: np.ndarray | list[float] | tuple[float, ...]
    ) -> tuple[np.ndarray, ...]:
        """Return K float64 vectors of shape (V,) in offset order.

        dtype: float64 throughout.  The only Python loop over K copies
        each row into an independent array.  The softmax normalisation
        is vectorised.  Extreme negative shifts may underflow to 0;
        this is expected and not masked.  The expected overflow of the
        ``logits - max_per_head`` subtraction (e.g. ``1e308 - (-1e308)``)
        is caught locally by ``np.errstate`` so that a caller enforcing
        ``np.errstate(over="raise")`` does not see it.
        """
        h = self._validate_hidden(hidden)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            logits = self._W @ h  # (K, V)
        if not np.all(np.isfinite(logits)):
            raise ValueError(
                "projection produced non-finite logits; reduce hidden "
                "magnitude or rescale weights"
            )
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            max_per_head = np.max(logits, axis=1, keepdims=True)
            shifted = logits - max_per_head  # may become -inf for tiny logits
            exp_logits = np.exp(shifted)  # expected underflow -> 0
            denom = np.sum(exp_logits, axis=1, keepdims=True)  # >= 1
            probs = exp_logits / denom
        if not np.all(np.isfinite(probs)):
            raise RuntimeError("internal invariant violated: non-finite softmax output")
        return tuple(probs[k].copy() for k in range(self._num_heads))

    def _validate_hidden(self, hidden: Any) -> np.ndarray:
        if isinstance(hidden, (str, bytes)):
            raise TypeError("hidden must be a real vector, not str/bytes")
        arr = np.asarray(hidden)
        if arr.dtype.kind not in "fiu":
            raise TypeError(f"hidden must have real numeric dtype, got {arr.dtype}")
        if arr.ndim != 1 or arr.shape[0] != self._d_model:
            raise ValueError(
                f"hidden must have shape ({self._d_model},), got {arr.shape}"
            )
        arr = arr.astype(np.float64, copy=False)
        if not np.all(np.isfinite(arr)):
            raise ValueError("hidden contains non-finite values")
        return arr


class PrefixTrie:
    """Compact prefix trie over retained complete candidate paths.

    Node 0 is a synthetic root (depth 0, token ``None``) representing the
    existing prefix; it is *not* an emitted token.  Each edge key is a
    token under a specific parent, so the same token under different
    parents yields distinct nodes.  Node IDs are assigned in DFS
    first-seen order, guaranteeing parent-before-child.

    Direct construction validates structural invariants so that a
    hand-built trie cannot break traversal termination:
      * all four arrays have equal length;
      * root is parents[0]=-1, tokens[0]=None, depths[0]=0;
      * parents[i] < i for i >= 1 (parent-before-child);
      * depths[i] == depths[parents[i]] + 1;
      * non-root tokens are non-negative integers;
      * every child mapping points to an existing node with the matching
        token, and no extraneous edges exist.
    The ``children`` mapping is exposed as a read-only proxy.
    """

    __slots__ = ("children", "depths", "parents", "tokens")

    def __init__(
        self,
        parents: tuple[int, ...],
        tokens: tuple[int | None, ...],
        depths: tuple[int, ...],
        children: tuple[dict[int, int], ...],
    ) -> None:
        n = len(parents)
        if not (n == len(tokens) == len(depths) == len(children)):
            raise ValueError("PrefixTrie arrays must have equal length")
        if n == 0:
            raise ValueError("PrefixTrie must have at least a root node")
        if parents[0] != -1 or tokens[0] is not None or depths[0] != 0:
            raise ValueError(
                "PrefixTrie root must be parents[0]=-1, tokens[0]=None, depths[0]=0"
            )
        for i in range(1, n):
            if not 0 <= parents[i] < i:
                raise ValueError(
                    f"PrefixTrie parent of node {i} must be in [0, {i}), got {parents[i]}"
                )
            if depths[i] != depths[parents[i]] + 1:
                raise ValueError(
                    f"PrefixTrie depth of node {i} must equal depth(parent)+1"
                )
            _as_nonnegative_int(tokens[i], f"PrefixTrie token[{i}]")
        for i in range(1, n):
            parent = parents[i]
            tok = tokens[i]
            if children[parent].get(tok) != i:
                raise ValueError(
                    f"PrefixTrie children[{parent}][{tok}] must map to node {i}"
                )
        if sum(len(ch) for ch in children) != n - 1:
            raise ValueError("PrefixTrie contains extraneous child edges")
        self.parents = parents
        self.tokens = tokens
        self.depths = depths
        self.children = tuple(MappingProxyType(dict(ch)) for ch in children)

    def __len__(self) -> int:
        return len(self.parents)

    @property
    def num_nodes(self) -> int:
        return len(self.parents)

    def path_tokens(self, node_id: int) -> tuple[int, ...]:
        """Token tuple from root-exclusive to ``node_id`` (inclusive)."""
        if _is_bool(node_id):
            raise TypeError("node_id must be a non-negative integer, not bool")
        if not isinstance(node_id, (int, np.integer)):
            raise TypeError(f"node_id must be an integer, got {type(node_id).__name__}")
        node_id = int(node_id)
        if node_id < 0 or node_id >= self.num_nodes:
            raise IndexError(f"node_id must be in [0, {self.num_nodes}), got {node_id}")
        out: list[int] = []
        j = node_id
        while j != 0:
            out.append(self.tokens[j])  # type: ignore[arg-type]
            j = self.parents[j]
        return tuple(reversed(out))


def build_prefix_trie(
    paths: list[tuple[int, ...]] | tuple[tuple[int, ...], ...],
) -> PrefixTrie:
    """Build a compact prefix trie; shared prefixes are merged.

    Node-ID order is DFS first-seen (per contract: stable IDs, parent
    before child; the exact traversal is implementation detail).
    """
    if not isinstance(paths, (list, tuple)):
        raise TypeError("paths must be a list/tuple of token sequences")
    parents: list[int] = [-1]
    tokens: list[int | None] = [None]
    depths: list[int] = [0]
    children: list[dict[int, int]] = [{}]

    for path in paths:
        if isinstance(path, (str, bytes)):
            raise TypeError("each path must be a sequence of token IDs")
        if not isinstance(path, (list, tuple)):
            raise TypeError("each path must be a list/tuple of token IDs")
        if len(path) == 0:
            raise ValueError("each path must be nonempty")
        current = 0
        for depth, tok in enumerate(path, start=1):
            tok_i = _as_nonnegative_int(tok, "path token")
            ch = children[current]
            if tok_i in ch:
                current = ch[tok_i]
            else:
                new_id = len(parents)
                parents.append(current)
                tokens.append(tok_i)
                depths.append(depth)
                children.append({})
                ch[tok_i] = new_id
                current = new_id

    return PrefixTrie(
        parents=tuple(parents),
        tokens=tuple(tokens),
        depths=tuple(depths),
        children=tuple(children),
    )


def build_ancestry_mask(trie: PrefixTrie) -> np.ndarray:
    """Additive attention mask: ``0`` on self + ancestors, ``-inf`` elsewhere.

    ``-inf`` (not a finite sentinel) is used so that ``softmax`` exactly
    zeroes the weight of non-ancestor keys; a finite sentinel would leak.
    The root row sees only the root.
    """
    M = trie.num_nodes
    mask = np.full((M, M), -np.inf, dtype=np.float64)
    for i in range(M):
        j = i
        while j != -1:
            mask[i, j] = 0.0
            j = trie.parents[j]
    return mask


class MedusaSpeculativeEngine:
    """Turn per-step head distributions into committed tokens.

    Contract
    --------
    ``step(prefix_tokens) -> (accepted_tokens: list[int], next_token: int)``

    The engine calls ``head_probs_fn(prefix_copy)`` exactly once, ranks
    complete candidate paths, and calls ``verify_fn(prefix_copy,
    candidate_path_copy)`` exactly once per retained path, in ranked
    order.  The engine selects the candidate with the largest
    ``accepted_len`` (ties broken by earliest rank) and returns that
    candidate's contiguous prefix plus its paired next token.

    No extra verifier call is made to retrieve the bonus token.  The
    engine has no RNG and no cross-step state.

    Notes
    -----
    The callback API cannot independently certify the target's decisions.
    A greedy target verifier can guarantee greedy equivalence only if it
    checks each token against the target argmax at its *actual* prefix
    and returns the target argmax at the first mismatch or after the
    full path.  This engine does not assume arbitrary callbacks are
    correct; it only validates the *shape* of the response.
    """

    def __init__(
        self,
        head_probs_fn: Callable[
            [list[int]], list[Mapping[int, float]] | tuple[Mapping[int, float], ...]
        ],
        verify_fn: Callable[[list[int], list[int]], tuple[int, int]],
        top_k_per_head: int | list[int] | tuple[int, ...],
        max_candidates: int,
    ) -> None:
        if not callable(head_probs_fn):
            raise TypeError("head_probs_fn must be callable")
        if not callable(verify_fn):
            raise TypeError("verify_fn must be callable")
        self._head_probs_fn = head_probs_fn
        self._verify_fn = verify_fn
        self._top_k_spec = self._parse_top_k_spec(top_k_per_head)
        self._max_candidates = _as_positive_int(max_candidates, "max_candidates")

    @staticmethod
    def _parse_top_k_spec(spec: Any) -> tuple[str, Any]:
        if _is_bool(spec):
            raise TypeError("top_k_per_head must not be bool")
        if isinstance(spec, (int, np.integer)):
            return ("broadcast", _as_positive_int(spec, "top_k_per_head"))
        if isinstance(spec, (list, tuple)):
            if len(spec) == 0:
                raise ValueError("top_k_per_head sequence must be nonempty")
            return (
                "per_head",
                tuple(_as_positive_int(x, "top_k_per_head[i]") for x in spec),
            )
        raise TypeError(
            "top_k_per_head must be a positive int or a sequence of positive ints"
        )

    def step(self, prefix_tokens: list[int] | tuple[int, ...]) -> tuple[list[int], int]:
        prefix = self._validate_and_copy_prefix(prefix_tokens)

        raw = self._head_probs_fn(list(prefix))
        head_dists = self._validate_head_distributions(raw)
        K = len(head_dists)

        caps = self._resolve_caps(K)
        ranked_supports = self._rank_per_head(head_dists, caps)
        ranked_paths = self._enumerate_ranked_paths(ranked_supports)

        best: tuple[int, tuple[int, ...]] | None = None
        best_len = -1
        for token_tuple in ranked_paths:
            response = self._verify_fn(list(prefix), list(token_tuple))
            accepted_len, next_token = self._validate_verify_response(response, K)
            if accepted_len > best_len:
                best_len = accepted_len
                best = (next_token, token_tuple)

        if best is None:  # invariant: ranked_paths is nonempty by construction
            raise RuntimeError(
                "internal invariant violated: no candidate path produced"
            )
        next_token, token_tuple = best
        return list(token_tuple[:best_len]), next_token

    def _validate_and_copy_prefix(self, prefix_tokens: Any) -> list[int]:
        if isinstance(prefix_tokens, (str, bytes)):
            raise TypeError("prefix_tokens must be a sequence of token IDs")
        if isinstance(prefix_tokens, Mapping):
            raise TypeError("prefix_tokens must be a sequence, not a mapping")
        if not isinstance(prefix_tokens, (list, tuple)):
            raise TypeError("prefix_tokens must be a list or tuple of token IDs")
        as_list = list(prefix_tokens)
        if len(as_list) == 0:
            raise ValueError("prefix_tokens must be nonempty")
        return [
            _as_nonnegative_int(tok, f"prefix_tokens[{i}]")
            for i, tok in enumerate(as_list)
        ]

    def _validate_head_distributions(self, raw: Any) -> list[dict[int, float]]:
        if isinstance(raw, Mapping):
            raise TypeError(
                "head_probs_fn must return a sequence of mappings, not a single mapping"
            )
        if not isinstance(raw, (list, tuple)):
            raise TypeError("head_probs_fn must return a list/tuple of mappings")
        if len(raw) == 0:
            raise ValueError("head_probs_fn returned an empty collection")

        validated: list[dict[int, float]] = []
        for k, dist in enumerate(raw):
            if not isinstance(dist, Mapping):
                raise TypeError(f"head {k} distribution must be a Mapping")
            if len(dist) == 0:
                raise ValueError(f"head {k} distribution is empty")
            clean: dict[int, float] = {}
            values: list[float] = []
            for tok, p in dist.items():
                tok_i = _as_nonnegative_int(tok, f"head {k} token")
                pf = _as_real_scalar(p, f"head {k} probability")
                if not math.isfinite(pf):
                    raise ValueError(f"head {k} probability is not finite: {pf}")
                if p < 0 or pf < 0.0:
                    raise ValueError(f"head {k} probability is negative: {pf}")
                if isinstance(p, np.floating) and p > 0 and pf == 0.0:
                    raise ValueError(
                        f"head {k} probability {p!r} underflows to zero in float64"
                    )
                clean[tok_i] = pf
                values.append(pf)
            if not values:
                raise ValueError(f"head {k} distribution is empty")
            try:
                total = math.fsum(values)  # order-independent sum
            except OverflowError as e:
                raise ValueError(f"head {k} distribution sum overflows float64") from e
            if total == 0.0:
                raise ValueError(f"head {k} distribution is all-zero")
            if abs(total - 1.0) > _DIST_SUM_ATOL:
                raise ValueError(
                    f"head {k} distribution sums to {total}, outside "
                    f"|sum-1| <= {_DIST_SUM_ATOL}"
                )
            if total != 1.0:
                inv = 1.0 / total
                clean = {t: p * inv for t, p in clean.items()}
            validated.append(clean)
        return validated

    def _resolve_caps(self, K: int) -> list[int]:
        kind, val = self._top_k_spec
        if kind == "broadcast":
            return [val] * K
        if len(val) != K:
            raise ValueError(
                f"top_k_per_head has length {len(val)} but "
                f"head_probs_fn returned {K} heads"
            )
        return list(val)

    @staticmethod
    def _rank_per_head(
        head_dists: list[dict[int, float]], caps: list[int]
    ) -> list[list[tuple[int, float]]]:
        ranked: list[list[tuple[int, float]]] = []
        for dist, cap in zip(head_dists, caps):
            entries = [(tok, p) for tok, p in dist.items() if p > 0.0]
            entries.sort(key=lambda tp: (-tp[1], tp[0]))
            entries = entries[:cap]
            if not entries:
                raise ValueError("head support is empty after zero-mass filtering")
            ranked.append(entries)
        return ranked

    def _enumerate_ranked_paths(
        self, ranked_supports: list[list[tuple[int, float]]]
    ) -> list[tuple[int, ...]]:
        K = len(ranked_supports)
        sizes = [len(s) for s in ranked_supports]

        product = 1
        for s in sizes:
            product *= s
            if product >= self._max_candidates:
                product = self._max_candidates
                break
        C = min(self._max_candidates, product)

        def token_tuple_of(idx: tuple[int, ...]) -> tuple[int, ...]:
            return tuple(ranked_supports[k][idx[k]][0] for k in range(K))

        def score_of(idx: tuple[int, ...]) -> float:
            total = 0.0
            for k in range(K):
                total += math.log(ranked_supports[k][idx[k]][1])
            return total

        start_idx = (0,) * K
        heap: list[tuple[float, tuple[int, ...]]] = [(-score_of(start_idx), start_idx)]
        visited: set[tuple[int, ...]] = {start_idx}
        results: list[tuple[int, ...]] = []

        while heap and len(results) < C:
            _neg_score, idx_tuple = heapq.heappop(heap)
            results.append(token_tuple_of(idx_tuple))
            if len(results) >= C:
                break
            for k in range(K):
                if idx_tuple[k] + 1 >= sizes[k]:
                    continue
                new_idx = list(idx_tuple)
                new_idx[k] += 1
                new_idx_t = tuple(new_idx)
                if new_idx_t in visited:
                    continue
                visited.add(new_idx_t)
                heapq.heappush(heap, (-score_of(new_idx_t), new_idx_t))

        return results

    @staticmethod
    def _validate_verify_response(resp: Any, K: int) -> tuple[int, int]:
        if not isinstance(resp, (tuple, list)) or len(resp) != 2:
            raise TypeError(
                f"verify_fn must return (accepted_len, next_token), got {resp!r}"
            )
        accepted_len = _as_nonnegative_int(resp[0], "accepted_len")
        if accepted_len > K:
            raise ValueError(
                f"accepted_len {accepted_len} exceeds candidate length {K}"
            )
        next_token = _as_nonnegative_int(resp[1], "next_token")
        return accepted_len, next_token
