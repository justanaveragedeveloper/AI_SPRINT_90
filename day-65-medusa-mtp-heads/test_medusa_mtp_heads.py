"""Test suite for day65_medusa_mtp_heads.

Test classification is assessed through assertion tracing:
  [ROBUST]   catches a specific mutated implementation
  [CONTRACT] catches a changed public interface
  [GUARD]    catches a defensive validation failure

Node-ID note: ``build_prefix_trie`` assigns node IDs in DFS first-seen
order.  For ``[(2,5),(2,6),(3,5)]`` the IDs are
``[(), (2,), (2,5), (2,6), (3,), (3,5)]``.  Tests below reflect that
ordering; the contract permits any stable parent-before-child order.
"""

import heapq
import itertools
import math

import numpy as np
import pytest
from day65_medusa_mtp_heads import (
    MedusaHeadBank,
    MedusaSpeculativeEngine,
    build_ancestry_mask,
    build_prefix_trie,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_bank_with_weights(W: np.ndarray) -> MedusaHeadBank:
    K, V, d = W.shape
    bank = MedusaHeadBank(d_model=d, vocab_size=V, num_heads=K, seed=0)
    bank._W = np.array(W, dtype=np.float64, copy=True)
    return bank


def _reference_head_distribution(W_k: np.ndarray, h: np.ndarray) -> np.ndarray:
    V, d = W_k.shape
    logits = np.array([sum(W_k[v, i] * h[i] for i in range(d)) for v in range(V)])
    m = logits.max()
    e = np.exp(logits - m)
    return e / e.sum()


def _exhaustive_ranked_paths(head_dists, caps, max_candidates):
    """Independent itertools.product oracle using the same score formula and tie-break."""
    per_head = []
    for dist, cap in zip(head_dists, caps):
        entries = [(tok, p) for tok, p in dist.items() if p > 0.0]
        entries.sort(key=lambda tp: (-tp[1], tp[0]))
        entries = entries[:cap]
        per_head.append(entries)
    combos = list(itertools.product(*[range(len(e)) for e in per_head]))
    scored = []
    for combo in combos:
        tokens = tuple(per_head[k][combo[k]][0] for k in range(len(per_head)))
        score = 0.0
        for k in range(len(per_head)):
            score += math.log(per_head[k][combo[k]][1])
        scored.append((combo, tokens, score))
    scored.sort(key=lambda cts: (-cts[2], cts[0]))
    product = 1
    for e in per_head:
        product *= len(e)
    C = min(max_candidates, product)
    return [ts for _, ts, _ in scored[:C]]


# ===========================================================================
# MedusaHeadBank
# ===========================================================================


def test_analytical_oracle_non_square():
    K, V, d = 3, 5, 4
    rng = np.random.default_rng(42)
    W = rng.standard_normal((K, V, d))
    bank = _make_bank_with_weights(W)
    h = rng.standard_normal(d)
    dists = bank.predict_distributions(h)
    assert len(dists) == K
    for k in range(K):
        ref = _reference_head_distribution(W[k], h)
        np.testing.assert_allclose(dists[k], ref, atol=1e-12, rtol=0)
        assert dists[k].dtype == np.float64
        assert dists[k].shape == (V,)


def test_head_ordering_and_distinct_outputs():
    K, _V, _d = 3, 4, 2
    W = np.array(
        [
            [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6], [0.7, 0.8]],
            [[0.8, 0.7], [0.6, 0.5], [0.4, 0.3], [0.2, 0.1]],
            [[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 2.0]],
        ]
    )
    bank = _make_bank_with_weights(W)
    h = np.array([1.0, 0.0])
    dists = bank.predict_distributions(h)
    for k in range(K):
        logits = W[k] @ h
        e = np.exp(logits - logits.max())
        ref = e / e.sum()
        np.testing.assert_allclose(dists[k], ref, atol=1e-12)
    assert not np.allclose(dists[0], dists[1])
    assert not np.allclose(dists[1], dists[2])
    assert not np.allclose(dists[0], dists[2])


def test_zero_hidden_gives_uniform():
    bank = MedusaHeadBank(d_model=8, vocab_size=6, num_heads=3, seed=0)
    dists = bank.predict_distributions(np.zeros(8))
    for d in dists:
        np.testing.assert_allclose(d, np.full(6, 1.0 / 6), atol=1e-15)


def test_extreme_logits_no_nan():
    bank = _make_bank_with_weights(np.array([[[1000.0], [999.0], [-1000.0]]]))
    d = bank.predict_distributions(np.array([1.0]))[0]
    assert np.all(np.isfinite(d))
    assert np.isclose(d.sum(), 1.0, atol=1e-12)
    assert d[2] == 0.0
    assert d[0] > d[1]


def test_extreme_logits_strict_errstate():
    bank = _make_bank_with_weights(np.array([[[1e308], [-1e308]]]))
    h = np.array([1.0])
    with np.errstate(over="raise", under="raise", invalid="raise"):
        d = bank.predict_distributions(h)[0]
    assert d[0] == 1.0 and d[1] == 0.0


def test_per_head_additive_shift_invariance():
    bank = MedusaHeadBank(d_model=4, vocab_size=5, num_heads=2, seed=0)
    h = np.ones(4)
    before = bank.predict_distributions(h)
    bank._W[0] += 1e6
    after = bank.predict_distributions(h)
    np.testing.assert_allclose(after[0], before[0], atol=1e-12)
    np.testing.assert_array_equal(after[1], before[1])


def test_projection_overflow_rejection():
    bank = MedusaHeadBank(d_model=4, vocab_size=3, num_heads=2, seed=0)
    bank._W = np.full((2, 3, 4), 1e10)
    h = np.full(4, 1e308)
    with (
        np.errstate(over="ignore", invalid="ignore"),
        pytest.raises(ValueError, match="non-finite"),
    ):
        bank.predict_distributions(h)


def test_seed_isolation_from_global_rng():
    np.random.seed(12345)
    w1 = MedusaHeadBank(4, 3, 2, seed=7)._W.copy()
    np.random.seed(99999)
    w2 = MedusaHeadBank(4, 3, 2, seed=7)._W.copy()
    np.testing.assert_array_equal(w1, w2)


def test_global_rng_untouched_by_bank_creation():
    np.random.seed(12345)
    before = np.random.get_state()
    MedusaHeadBank(4, 5, 2, seed=7)
    after = np.random.get_state()
    assert before[0] == after[0]
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]


def test_different_seeds_differ_on_nonzero_hidden():
    a = MedusaHeadBank(4, 5, 2, seed=1)
    b = MedusaHeadBank(4, 5, 2, seed=2)
    h = np.ones(4)
    da, db = a.predict_distributions(h), b.predict_distributions(h)
    assert any(not np.allclose(x, y) for x, y in zip(da, db))


def test_same_seed_reproducible():
    a = MedusaHeadBank(4, 5, 2, seed=42)
    b = MedusaHeadBank(4, 5, 2, seed=42)
    np.testing.assert_array_equal(a._W, b._W)
    h = np.arange(4, dtype=np.float64)
    for x, y in zip(a.predict_distributions(h), b.predict_distributions(h)):
        np.testing.assert_array_equal(x, y)


def test_output_mutation_isolation():
    bank = MedusaHeadBank(4, 5, 2, seed=0)
    h = np.ones(4)
    d1 = bank.predict_distributions(h)
    original = d1[0].copy()
    d1[0][:] = -999.0
    d2 = bank.predict_distributions(h)
    np.testing.assert_array_equal(d2[0], original)


def test_output_arrays_independent():
    bank = MedusaHeadBank(4, 5, 3, seed=0)
    dists = bank.predict_distributions(np.ones(4))
    original_1 = dists[1].copy()
    dists[0][:] = -999.0
    np.testing.assert_array_equal(dists[1], original_1)


@pytest.mark.parametrize(
    "kw",
    [
        {"d_model": True, "vocab_size": 4, "num_heads": 2, "seed": 0},
        {"d_model": 4, "vocab_size": False, "num_heads": 2, "seed": 0},
        {"d_model": 4, "vocab_size": 4, "num_heads": True, "seed": 0},
    ],
)
def test_rejects_bool_dimensions(kw):
    with pytest.raises(TypeError):
        MedusaHeadBank(**kw)


@pytest.mark.parametrize(
    "kw",
    [
        {"d_model": 0, "vocab_size": 4, "num_heads": 2, "seed": 0},
        {"d_model": 4, "vocab_size": -1, "num_heads": 2, "seed": 0},
        {"d_model": 4, "vocab_size": 4, "num_heads": 0, "seed": 0},
    ],
)
def test_rejects_nonpositive_dimensions(kw):
    with pytest.raises(ValueError):
        MedusaHeadBank(**kw)


def test_rejects_bool_seed():
    with pytest.raises(TypeError):
        MedusaHeadBank(4, 4, 2, seed=True)


@pytest.mark.parametrize(
    "bad",
    [
        np.ones((2, 4)),
        np.ones(3),
        np.ones(5),
        np.array([np.nan, 1, 1, 1]),
        np.array([np.inf, 1, 1, 1]),
        "not an array",
        np.array([True, False, True, True]),
    ],
)
def test_rejects_invalid_hidden(bad):
    bank = MedusaHeadBank(4, 4, 2, seed=0)
    with pytest.raises((TypeError, ValueError)):
        bank.predict_distributions(bad)


def test_hidden_not_silently_flattened():
    bank = MedusaHeadBank(4, 4, 2, seed=0)
    with pytest.raises(ValueError):
        bank.predict_distributions(np.ones((1, 4)))


def test_returns_float64_vectors():
    bank = MedusaHeadBank(3, 5, 2, seed=0)
    dists = bank.predict_distributions(np.ones(3))
    assert all(d.dtype == np.float64 for d in dists)
    assert all(d.shape == (5,) for d in dists)


# ===========================================================================
# MedusaSpeculativeEngine — ranking
# ===========================================================================


# [SMOKE / THEATER] Preserved from the supplied starter.  Passes even
# against a broken engine that ignores verify_fn and returns the head
# argmax per head plus any bonus.  Do not cite as evidence of correctness.
def test_starter_commits_matching_prefix():
    def head_probs_fn(prefix):
        return [{2: 0.8, 3: 0.2}, {5: 0.7, 6: 0.3}]

    def verify_fn(prefix, candidate_path):
        accepted, expected = 0, [2, 5]
        for tok, exp in zip(candidate_path, expected):
            if tok == exp:
                accepted += 1
            else:
                break
        return accepted, 7

    engine = MedusaSpeculativeEngine(head_probs_fn, verify_fn, 1, 4)
    accepted, next_token = engine.step(prefix_tokens=[1, 10])
    assert accepted == [2, 5]
    assert next_token == 7


@pytest.mark.parametrize(
    "dists,caps,cap",
    [
        ([{0: 0.6, 1: 0.4}, {0: 0.6, 1: 0.4}], [2, 2], 4),
        ([{0: 0.6, 1: 0.4}, {0: 0.6, 1: 0.4}], [2, 2], 2),
        ([{0: 0.5, 1: 0.3, 2: 0.2}, {3: 0.5, 4: 0.3, 5: 0.2}], [3, 3], 5),
        ([{0: 0.5, 1: 0.3, 2: 0.2}, {3: 0.5, 4: 0.3, 5: 0.2}], [1, 3], 3),
        ([{0: 0.5, 1: 0.5}, {0: 0.5, 1: 0.5}], [2, 2], 100),
    ],
)
def test_ranked_paths_match_exhaustive_oracle(dists, caps, cap):
    def head_probs_fn(prefix):
        return [{**d} for d in dists]

    calls = []

    def verify_fn(prefix, path):
        calls.append(tuple(path))
        return (0, 0)

    engine = MedusaSpeculativeEngine(head_probs_fn, verify_fn, caps, cap)
    engine.step([0])
    assert calls == _exhaustive_ranked_paths(dists, caps, cap)


def test_shuffled_mapping_order_does_not_affect_ranking():
    d1 = {0: 0.25, 1: 0.25, 2: 0.25, 3: 0.25}
    d2 = {3: 0.25, 1: 0.25, 0: 0.25, 2: 0.25}

    def collect(d):
        def head_probs_fn(prefix):
            return [{**d}]

        calls = []

        def verify_fn(prefix, path):
            calls.append(tuple(path))
            return (0, 0)

        MedusaSpeculativeEngine(head_probs_fn, verify_fn, 4, 4).step([0])
        return calls

    assert collect(d1) == collect(d2) == [(0,), (1,), (2,), (3,)]


def test_asymmetric_per_head_caps():
    dists = [
        {0: 0.5, 1: 0.3, 2: 0.2},
        {3: 0.5, 4: 0.3, 5: 0.2},
    ]

    def head_probs_fn(prefix):
        return [{**d} for d in dists]

    calls = []

    def verify_fn(prefix, path):
        calls.append(tuple(path))
        return (0, 0)

    MedusaSpeculativeEngine(head_probs_fn, verify_fn, [1, 3], 3).step([0])
    assert calls == [(0, 3), (0, 4), (0, 5)]


@pytest.mark.parametrize("cap,expected", [(1, 1), (4, 4), (10, 4)])
def test_cap_boundaries(cap, expected):
    def head_probs_fn(prefix):
        return [{0: 0.6, 1: 0.4}, {0: 0.6, 1: 0.4}]

    calls = []

    def verify_fn(prefix, path):
        calls.append(tuple(path))
        return (0, 0)

    MedusaSpeculativeEngine(head_probs_fn, verify_fn, 2, cap).step([0])
    assert len(calls) == expected


def test_zero_mass_ignored():
    def head_probs_fn(prefix):
        return [{0: 1.0, 1: 0.0}, {0: 1.0, 1: 0.0}]

    calls = []

    def verify_fn(prefix, path):
        calls.append(tuple(path))
        return (0, 0)

    MedusaSpeculativeEngine(head_probs_fn, verify_fn, 2, 10).step([0])
    assert calls == [(0, 0)]


def test_top_k_clamped_to_positive_support():
    def head_probs_fn(prefix):
        return [{0: 1.0}, {0: 1.0}]

    calls = []

    def verify_fn(prefix, path):
        calls.append(tuple(path))
        return (0, 0)

    MedusaSpeculativeEngine(head_probs_fn, verify_fn, 10, 10).step([0])
    assert calls == [(0, 0)]


def test_singleton_support():
    def head_probs_fn(prefix):
        return [{4: 1.0}, {5: 1.0}]

    calls = []

    def verify_fn(prefix, path):
        calls.append(tuple(path))
        return (2, 6)

    accepted, nxt = MedusaSpeculativeEngine(head_probs_fn, verify_fn, 1, 10).step([0])
    assert calls == [(4, 5)]
    assert accepted == [4, 5] and nxt == 6


def test_log_scoring_distinguishes_underflowing_paths():
    tiny_a = 1e-100
    tiny_b = 1e-200
    large = 1.0 - tiny_a - tiny_b
    dist = {0: tiny_a, 1: tiny_b, 2: large}
    dists = [dict(dist) for _ in range(4)]
    caps = [3] * 4
    cap = 3**4  # 81, full enumeration

    def head_probs_fn(prefix):
        return [{**d} for d in dists]

    calls = []

    def verify_fn(prefix, path):
        calls.append(tuple(path))
        return (0, 0)

    MedusaSpeculativeEngine(head_probs_fn, verify_fn, caps, cap).step([0])

    per_head = [[(2, large), (0, tiny_a), (1, tiny_b)] for _ in range(4)]
    combos = list(itertools.product(range(3), repeat=4))
    scored = []
    for combo in combos:
        tokens = tuple(per_head[k][combo[k]][0] for k in range(4))
        score = 0.0
        for k in range(4):
            score += math.log(per_head[k][combo[k]][1])
        scored.append((combo, tokens, score))
    scored.sort(key=lambda cts: (-cts[2], cts[0]))
    expected = [ts for _, ts, _ in scored]

    assert calls == expected
    assert tiny_a**4 == 0.0


def test_bounded_generation_does_not_materialize_product(monkeypatch):
    V, K, cap = 100, 4, 10

    product_calls = [0]
    original_product = itertools.product

    def counting_product(*args, **kwargs):
        product_calls[0] += 1
        return original_product(*args, **kwargs)

    monkeypatch.setattr(itertools, "product", counting_product)

    push_count = [0]
    original_push = heapq.heappush

    def counting_push(heap, item):
        push_count[0] += 1
        return original_push(heap, item)

    monkeypatch.setattr(heapq, "heappush", counting_push)

    def head_probs_fn(prefix):
        return [{i: 1.0 / V for i in range(V)} for _ in range(K)]

    calls = []

    def verify_fn(prefix, path):
        calls.append(tuple(path))
        return (0, 0)

    MedusaSpeculativeEngine(head_probs_fn, verify_fn, V, cap).step([0])

    assert len(calls) == cap
    assert product_calls[0] == 0, "engine must not use itertools.product"
    # With the break-after-C-th-pop rule, pushes are at most (C-1)*K.
    assert 0 < push_count[0] <= (cap - 1) * K


def test_no_duplicate_paths():
    def head_probs_fn(prefix):
        return [{0: 0.5, 1: 0.5}] * 3

    calls = []

    def verify_fn(prefix, path):
        calls.append(tuple(path))
        return (0, 0)

    MedusaSpeculativeEngine(head_probs_fn, verify_fn, 2, 8).step([0])
    assert len(calls) == 8
    assert len(set(calls)) == len(calls)


# [ROBUST] Distinguishes index-tuple from token-tuple tie-breaking under
# exact arithmetic (not float rounding).  Both heads support {9: 0.75,
# 2: 0.25} sorting to [(9, 0.75), (2, 0.25)] (index 0 -> 9, index 1 -> 2).
# Scores: (0,0) best; (0,1) and (1,0) tie; (1,1) worst.  With cap=2:
#   index-tuple: (0,0) then (0,1)  -> [(9, 9), (9, 2)]
#   token-tuple: (0,0) then (1,0)  -> [(9, 9), (2, 9)]
# A token-tuple mutant fails this fixture.
def test_tie_break_deterministic_index_order():
    def head_probs_fn(prefix):
        return [
            {9: 0.75, 2: 0.25},
            {9: 0.75, 2: 0.25},
        ]

    calls = []

    def verify_fn(prefix, path):
        calls.append(tuple(path))
        return (0, 0)

    MedusaSpeculativeEngine(head_probs_fn, verify_fn, 2, 2).step([0])
    assert calls == [(9, 9), (9, 2)]


def test_distribution_sum_uses_fsum(monkeypatch):
    fsum_calls = [0]
    original_fsum = math.fsum

    def counting_fsum(iterable):
        fsum_calls[0] += 1
        return original_fsum(iterable)

    monkeypatch.setattr(math, "fsum", counting_fsum)

    def head_probs_fn(prefix):
        return [{0: 0.5, 1: 0.5}]

    MedusaSpeculativeEngine(head_probs_fn, lambda p, c: (0, 0), 1, 1).step([0])
    assert fsum_calls[0] > 0


# ===========================================================================
# MedusaSpeculativeEngine — trie + mask
# ===========================================================================


def test_trie_shared_prefix_vs_global_dedup():
    trie = build_prefix_trie([(2, 5), (2, 6), (3, 5)])
    assert trie.num_nodes == 6
    expected_paths = [(), (2,), (2, 5), (2, 6), (3,), (3, 5)]
    for i, expected in enumerate(expected_paths):
        assert trie.path_tokens(i) == expected


def test_trie_parent_depth_path_relations():
    trie = build_prefix_trie([(2, 5), (2, 6), (3, 5)])
    assert trie.parents[0] == -1 and trie.depths[0] == 0
    assert trie.parents[1] == 0 and trie.depths[1] == 1
    assert trie.parents[2] == 1 and trie.depths[2] == 2
    assert trie.parents[3] == 1 and trie.depths[3] == 2
    assert trie.parents[4] == 0 and trie.depths[4] == 1
    assert trie.parents[5] == 4 and trie.depths[5] == 2


def test_mask_matches_independent_prefix_oracle():
    trie = build_prefix_trie([(2, 5), (2, 6), (3, 5)])
    mask = build_ancestry_mask(trie)
    node_paths = [(), (2,), (2, 5), (2, 6), (3,), (3, 5)]
    M = len(node_paths)
    for i in range(M):
        for j in range(M):
            is_anc_or_self = (
                len(node_paths[j]) <= len(node_paths[i])
                and node_paths[i][: len(node_paths[j])] == node_paths[j]
            )
            if is_anc_or_self:
                assert mask[i, j] == 0.0, (i, j)
            else:
                assert mask[i, j] == -np.inf, (i, j)


def test_mask_dtype_and_exact_neg_inf():
    trie = build_prefix_trie([(1, 2), (1, 3)])
    assert trie.num_nodes == 4
    mask = build_ancestry_mask(trie)
    assert mask.dtype == np.float64
    assert mask[2, 3] == -np.inf and mask[3, 2] == -np.inf
    assert mask[1, 2] == -np.inf
    assert mask[2, 1] == 0.0
    assert mask[0, 0] == 0.0 and all(mask[0, j] == -np.inf for j in range(1, 4))


def test_trie_root_only():
    trie = build_prefix_trie([])
    assert trie.num_nodes == 1
    np.testing.assert_array_equal(build_ancestry_mask(trie), np.array([[0.0]]))


def test_trie_single_path():
    trie = build_prefix_trie([(4, 7, 9)])
    assert trie.num_nodes == 4
    assert [trie.depths[i] for i in range(4)] == [0, 1, 2, 3]
    assert [trie.tokens[i] for i in range(4)] == [None, 4, 7, 9]


def test_trie_repeated_token_at_different_depths():
    trie = build_prefix_trie([(5, 5)])
    assert trie.num_nodes == 3
    assert trie.tokens[1] == 5 and trie.tokens[2] == 5
    assert trie.parents[2] == 1


@pytest.mark.parametrize("bad", [-1, 99, True, 1.5])
def test_trie_path_tokens_rejects_invalid_id(bad):
    trie = build_prefix_trie([(1, 2)])
    with pytest.raises((IndexError, TypeError, ValueError)):
        trie.path_tokens(bad)


def test_trie_rejects_malformed_construction():
    with pytest.raises(ValueError):
        from day65_medusa_mtp_heads import PrefixTrie

        PrefixTrie(
            parents=(-1, 2, 0),
            tokens=(None, 1, 2),
            depths=(0, 1, 1),
            children=({}, {}, {}),
        )


# [GUARD] Fails if the child-mapping consistency guard is removed.  Node 1's
# token is 5, but children[0] claims node 1 has token 6.
def test_trie_rejects_inconsistent_children():
    from day65_medusa_mtp_heads import PrefixTrie

    with pytest.raises(ValueError):
        PrefixTrie(
            parents=(-1, 0),
            tokens=(None, 5),
            depths=(0, 1),
            children=({6: 1}, {}),
        )


# [GUARD] Fails if the extraneous-edge count guard is removed.  Node 99
# does not exist; every legitimate node has its required edge, so the
# children dicts sum to n children > n-1.
def test_trie_rejects_extraneous_edges():
    from day65_medusa_mtp_heads import PrefixTrie

    with pytest.raises(ValueError, match="extraneous"):
        PrefixTrie(
            parents=(-1, 0),
            tokens=(None, 5),
            depths=(0, 1),
            children=({5: 1, 6: 99}, {}),
        )


@pytest.mark.parametrize(
    "bad",
    [
        [()],
        [(-1,)],
        [(0, "x")],
    ],
)
def test_trie_builder_rejects_invalid(bad):
    with pytest.raises((ValueError, TypeError)):
        build_prefix_trie(bad)


# ===========================================================================
# MedusaSpeculativeEngine — prefix selection
# ===========================================================================


def test_longest_prefix_wins_over_highest_rank():
    responses = {
        (2, 5): (1, 8),
        (2, 6): (0, 0),
        (3, 5): (0, 0),
        (3, 6): (2, 7),
    }

    def head_probs_fn(prefix):
        return [{2: 0.6, 3: 0.4}, {5: 0.6, 6: 0.4}]

    def verify_fn(prefix, path):
        return responses[tuple(path)]

    accepted, nxt = MedusaSpeculativeEngine(head_probs_fn, verify_fn, 2, 4).step([1])
    assert accepted == [3, 6]
    assert nxt == 7


def test_tie_equal_lengths_choose_first_ranked():
    responses = {(0,): (1, 100), (1,): (1, 200)}

    def head_probs_fn(prefix):
        return [{0: 0.6, 1: 0.4}]

    def verify_fn(prefix, path):
        return responses[tuple(path)]

    accepted, nxt = MedusaSpeculativeEngine(head_probs_fn, verify_fn, 2, 2).step([0])
    assert accepted == [0] and nxt == 100


def test_zero_accepted_returns_empty_list():
    def head_probs_fn(prefix):
        return [{1: 1.0}, {2: 1.0}]

    def verify_fn(prefix, path):
        return (0, 7)

    accepted, nxt = MedusaSpeculativeEngine(head_probs_fn, verify_fn, 1, 1).step([0])
    assert accepted == [] and nxt == 7


def test_full_acceptance_returns_k_tokens_plus_bonus():
    def head_probs_fn(prefix):
        return [{1: 1.0}, {2: 1.0}, {3: 1.0}]

    def verify_fn(prefix, path):
        return (3, 9)

    accepted, nxt = MedusaSpeculativeEngine(head_probs_fn, verify_fn, 1, 1).step([0])
    assert accepted == [1, 2, 3] and nxt == 9


def test_mismatch_followed_by_matching_suffix_not_committed():
    TARGET = {
        (0,): 2,
        (0, 2): 7,
        (0, 2, 5): 5,
        (0, 2, 5, 5): 5,
    }

    def target_argmax(ctx):
        return TARGET.get(ctx, 0)

    def verify_fn(prefix, path):
        for i, tok in enumerate(path):
            ctx = tuple(prefix) + tuple(path[:i])
            exp = target_argmax(ctx)
            if tok != exp:
                return i, exp
        return len(path), target_argmax(tuple(prefix) + tuple(path))

    def head_probs_fn(prefix):
        return [{2: 1.0}, {5: 1.0}, {5: 1.0}]

    accepted, nxt = MedusaSpeculativeEngine(head_probs_fn, verify_fn, 1, 1).step([0])
    assert accepted == [2] and nxt == 7


def test_greedy_equivalence_by_induction():
    VOCAB = 7

    def target_argmax(ctx):
        h = 0
        for t in ctx:
            h = (h * 31 + t + 7) % 1009
        return h % VOCAB

    def head_probs_fn(prefix):
        ctx = tuple(prefix)
        g0 = target_argmax(ctx)
        g1 = target_argmax(ctx + (g0,))
        return [
            {g0: 0.7, (g0 + 1) % VOCAB: 0.3},
            {g1: 0.7, (g1 + 1) % VOCAB: 0.3},
        ]

    def verify_fn(prefix, path):
        for i, tok in enumerate(path):
            ctx = tuple(prefix) + tuple(path[:i])
            exp = target_argmax(ctx)
            if tok != exp:
                return i, exp
        return len(path), target_argmax(tuple(prefix) + tuple(path))

    engine = MedusaSpeculativeEngine(head_probs_fn, verify_fn, 2, 4)
    for prefix in ([0], [3, 1], [5, 5, 5], [2, 4, 6, 1]):
        accepted, nxt = engine.step(prefix)
        emitted = list(accepted) + [nxt]
        greedy_ctx = list(prefix)
        expected = []
        for _ in range(len(emitted)):
            t = target_argmax(tuple(greedy_ctx))
            expected.append(t)
            greedy_ctx.append(t)
        assert emitted == expected, f"prefix={prefix}"


def test_engine_output_depends_on_full_context():
    VOCAB = 5

    def target_argmax(ctx):
        return (ctx[0] * 3 + len(ctx)) % VOCAB

    def head_probs_fn(prefix):
        return [{1: 1.0}, {2: 1.0}]

    def verify_fn(prefix, path):
        for i, tok in enumerate(path):
            ctx = tuple(prefix) + tuple(path[:i])
            exp = target_argmax(ctx)
            if tok != exp:
                return i, exp
        return len(path), target_argmax(tuple(prefix) + tuple(path))

    engine = MedusaSpeculativeEngine(head_probs_fn, verify_fn, 1, 1)
    out_a = engine.step([1, 9])
    out_b = engine.step([2, 9])
    assert out_a == ([], 0)
    assert out_b == ([], 3)


# ===========================================================================
# MedusaSpeculativeEngine — callback contract
# ===========================================================================


def test_callback_counts_and_ranked_order():
    recorded = []

    def head_probs_fn(prefix):
        recorded.append(("head", tuple(prefix)))
        return [{0: 0.6, 1: 0.4}, {0: 0.6, 1: 0.4}]

    def verify_fn(prefix, path):
        recorded.append(("verify", tuple(prefix), tuple(path)))
        return (0, 0)

    MedusaSpeculativeEngine(head_probs_fn, verify_fn, 2, 4).step([10, 20])

    head_calls = [r for r in recorded if r[0] == "head"]
    verify_calls = [r for r in recorded if r[0] == "verify"]
    assert len(head_calls) == 1
    assert head_calls[0] == ("head", (10, 20))
    assert len(verify_calls) == 4
    assert [r[2] for r in verify_calls] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert all(r[1] == (10, 20) for r in verify_calls)


# [ROBUST] Fails if the engine aliases caller-owned lists to callbacks.
# verify_paths retains the *actual* path argument reference; after the
# callback mutates it by appending -3, each stored path must show exactly
# one -3, proving each verify call received a fresh list object and that
# mutation does not leak across calls.  A shared-list mutant accumulates
# multiple -3s (or collapses to a single shared id) and fails here.
def test_callback_mutation_isolation():
    original = [1, 10]
    snapshot = list(original)
    verify_prefixes = []
    verify_paths = []

    def head_probs_fn(prefix):
        prefix.append(-1)
        return [{2: 0.6, 3: 0.4}, {5: 0.6, 6: 0.4}]

    def verify_fn(prefix, path):
        verify_prefixes.append(list(prefix))
        verify_paths.append(path)
        prefix.append(-2)
        path.append(-3)
        return (0, 0)

    MedusaSpeculativeEngine(head_probs_fn, verify_fn, 2, 4).step(original)

    assert original == snapshot
    assert all(p == [1, 10] for p in verify_prefixes)
    assert len({id(p) for p in verify_paths}) == len(verify_paths)
    assert all(p.count(-3) == 1 for p in verify_paths)


def test_callback_exception_propagates():
    def head_probs_fn(prefix):
        return [{0: 1.0}]

    def verify_fn(prefix, path):
        raise RuntimeError("verifier failed")

    with pytest.raises(RuntimeError, match="verifier failed"):
        MedusaSpeculativeEngine(head_probs_fn, verify_fn, 1, 1).step([0])


def test_head_callback_exception_propagates():
    def head_probs_fn(prefix):
        raise RuntimeError("head failed")

    def verify_fn(prefix, path):
        return (0, 0)

    with pytest.raises(RuntimeError, match="head failed"):
        MedusaSpeculativeEngine(head_probs_fn, verify_fn, 1, 1).step([0])


def test_invalid_response_from_losing_path_raises():
    counter = [0]

    def head_probs_fn(prefix):
        return [{0: 0.6, 1: 0.4}, {0: 0.6, 1: 0.4}]

    def verify_fn(prefix, path):
        counter[0] += 1
        if counter[0] == 1:
            return (2, 5)
        return (-1, 0)

    with pytest.raises(ValueError):
        MedusaSpeculativeEngine(head_probs_fn, verify_fn, 2, 4).step([0])


def test_repeated_calls_with_different_prefixes():
    proposals = []

    def head_probs_fn(prefix):
        proposals.append(list(prefix))
        return [{sum(prefix) % 10: 1.0}]

    def verify_fn(prefix, path):
        return (1, 0)

    engine = MedusaSpeculativeEngine(head_probs_fn, verify_fn, 1, 1)
    out1 = engine.step([1])
    out2 = engine.step([2])
    assert proposals == [[1], [2]]
    assert out1 == ([1], 0) and out2 == ([2], 0)


def test_repeated_calls_same_result():
    def head_probs_fn(prefix):
        return [{0: 0.6, 1: 0.4}, {0: 0.6, 1: 0.4}]

    def verify_fn(prefix, path):
        return (1, 9)

    engine = MedusaSpeculativeEngine(head_probs_fn, verify_fn, 2, 4)
    assert engine.step([0]) == engine.step([0])


@pytest.mark.parametrize(
    "bad",
    [
        (-1, 0),
        (True, 0),
        (1.5, 0),
        (3, 0),
        (1, -1),
        (1, True),
        (1, 1.5),
        (1,),
        (1, 0, 0),
        "x",
        None,
    ],
)
def test_invalid_verify_response_raises(bad):
    def head_probs_fn(prefix):
        return [{0: 1.0}, {0: 1.0}]

    def verify_fn(prefix, path):
        return bad

    with pytest.raises((TypeError, ValueError)):
        MedusaSpeculativeEngine(head_probs_fn, verify_fn, 1, 1).step([0])


@pytest.mark.parametrize(
    "bad",
    [
        [{0: 0.5}],
        [{0: -0.1, 1: 1.1}],
        [{0: float("nan"), 1: 1.0}],
        [{0: float("inf"), 1: 0.0}],
        [{0: 0.0, 1: 0.0}],
        [{-1: 1.0}],
        [{"a": 1.0}],
        [{True: 1.0}],
        [{}],
        [[]],
    ],
)
def test_invalid_head_distribution_raises(bad):
    def head_probs_fn(prefix):
        return bad

    def verify_fn(prefix, path):
        return (0, 0)

    with pytest.raises((TypeError, ValueError)):
        MedusaSpeculativeEngine(head_probs_fn, verify_fn, 1, 1).step([0])


@pytest.mark.parametrize("bad_prob", ["1.0", b"1.0", np.array([1.0]), np.array(1.0)])
def test_rejects_non_scalar_probability(bad_prob):
    def head_probs_fn(prefix):
        return [{0: bad_prob}]

    with pytest.raises(TypeError):
        MedusaSpeculativeEngine(head_probs_fn, lambda p, c: (0, 0), 1, 1).step([0])


def test_rejects_huge_int_probability():
    def head_probs_fn(prefix):
        return [{0: 10**400}]

    with pytest.raises(ValueError):
        MedusaSpeculativeEngine(head_probs_fn, lambda p, c: (0, 0), 1, 1).step([0])


def test_empty_head_collection_raises():
    def head_probs_fn(prefix):
        return []

    with pytest.raises(ValueError):
        MedusaSpeculativeEngine(head_probs_fn, lambda p, c: (0, 0), 1, 1).step([0])


def test_empty_prefix_raises():
    def head_probs_fn(prefix):
        return [{0: 1.0}]

    with pytest.raises(ValueError):
        MedusaSpeculativeEngine(head_probs_fn, lambda p, c: (0, 0), 1, 1).step([])


@pytest.mark.parametrize("bad_token", [-1, True, 1.5, "1", None])
def test_invalid_prefix_token_raises(bad_token):
    def head_probs_fn(prefix):
        return [{0: 1.0}]

    with pytest.raises((TypeError, ValueError)):
        MedusaSpeculativeEngine(head_probs_fn, lambda p, c: (0, 0), 1, 1).step(
            [0, bad_token]
        )


@pytest.mark.parametrize(
    "spec",
    [
        True,
        False,
        0,
        -1,
        1.5,
        "2",
        [0],
        [-1],
        [True],
        [1, 2, 0],
        [],
    ],
)
def test_top_k_spec_validation(spec):
    def head_probs_fn(prefix):
        return [{0: 1.0}]

    with pytest.raises((TypeError, ValueError)):
        MedusaSpeculativeEngine(head_probs_fn, lambda p, c: (0, 0), spec, 4)


def test_top_k_length_mismatch_raises():
    def head_probs_fn(prefix):
        return [{0: 1.0}, {0: 1.0}, {0: 1.0}]

    engine = MedusaSpeculativeEngine(head_probs_fn, lambda p, c: (0, 0), [1, 2], 4)
    with pytest.raises(ValueError, match="top_k_per_head has length"):
        engine.step([0])


@pytest.mark.parametrize("bad", [True, False, 0, -1, 1.5, "2", None])
def test_max_candidates_validation(bad):
    def head_probs_fn(prefix):
        return [{0: 1.0}]

    with pytest.raises((TypeError, ValueError)):
        MedusaSpeculativeEngine(head_probs_fn, lambda p, c: (0, 0), 1, bad)


def test_distribution_sum_tolerance():
    def tiny_off(prefix):
        return [{0: 0.5, 1: 0.5 + 5e-13}]

    def material_off(prefix):
        return [{0: 0.5, 1: 0.5 + 5e-12}]

    MedusaSpeculativeEngine(tiny_off, lambda p, c: (0, 0), 1, 1).step([0])
    with pytest.raises(ValueError):
        MedusaSpeculativeEngine(material_off, lambda p, c: (0, 0), 1, 1).step([0])


# ===========================================================================
# Property-test strategies (executable if Hypothesis available)
# ===========================================================================

# PROPERTY 1 (ranking): for any K in 1..4, any per-head distributions
#   over V in 1..5 tokens with positive probabilities summing to 1,
#   any shuffled mapping order, any per-head caps >= 1, and any path
#   cap C >= 1, the engine's ranked paths equal the top-C of the
#   exhaustive itertools.product oracle ranked by
#   (sum of log probs desc, index tuple asc).

# PROPERTY 2 (trie): for any set of complete paths, the trie has
#   M <= 1 + C*K nodes, every path maps to a node at depth K, shared
#   prefixes are merged, and distinct parents are never merged.

# PROPERTY 3 (mask): for any trie, mask[i, j] == 0 iff node j is node i
#   or an ancestor of node i; otherwise mask[i, j] == -inf exactly.

# PROPERTY 4 (projection): for any finite bounded float64 W of shape
#   (K, V, d) with V != d and any finite h of shape (d,), each head's
#   distribution equals the independently-computed scalar softmax.

# PROPERTY 5 (greedy equivalence): for any deterministic context-
#   dependent target table and any candidate budget, the engine's
#   emitted sequence equals repeated independent greedy decoding.


# ===========================================================================
# Not tested (and why):
# - Trained Medusa head quality: requires training, out of scope.
# - GPU / batched target forward: verifier callback is per-path; the
#   "parallel" draft property is not benchmarked.
# - Stochastic / residual sampling: this engine is deterministic.
# - Actual memory / latency benchmarks: complexity is argued.
# - KV-cache commit and prefix-visibility extension of the mask: the
#   local mask omits external prefix KV columns by design.
# - Multi-token-per-head MTP variants: the contract fixes independent
#   offset heads.
# - np.ndarray passed as top_k_per_head: deliberate contract narrowing.
# - Mapping-order sensitivity near the normalisation tolerance: with
#   math.fsum, the sum is order-independent.
# - Exponential tie-degradation in enumeration: eliminated by the
#   index-tuple tie-break, which bounds enumeration to exactly C pops.
# ===========================================================================

if __name__ == "__main__":
    pytest.main(["-v", __file__])
