# test_tree_speculative_decoding.py
"""
Tests for day64_tree_speculative_decoding.

Every test names the mutation it catches. ROBUST tests form the majority.
"""

import numpy as np
import pytest
from day64_tree_speculative_decoding import DraftTree, TreeSpeculativeDecoder

# ---------------------------------------------------------------------------
# [ROBUST] Mask and path extraction
# ---------------------------------------------------------------------------


def test_full_four_node_mask_oracle():
    # [ROBUST] fails if mask is triangular, reversed, or missing self
    tree = DraftTree(root_token=100)
    n1 = tree.add_node(parent_id=tree.root_id, token=10, prob=0.7)
    tree.add_node(parent_id=n1, token=20, prob=0.6)
    tree.add_node(parent_id=tree.root_id, token=30, prob=0.5)
    mask = tree.build_attention_mask()
    expected = np.array(
        [
            [0.0, -np.inf, -np.inf, -np.inf],
            [0.0, 0.0, -np.inf, -np.inf],
            [0.0, 0.0, 0.0, -np.inf],
            [0.0, -np.inf, -np.inf, 0.0],
        ],
        dtype=np.float64,
    )
    np.testing.assert_array_equal(mask, expected)
    assert mask.dtype == np.float64
    assert mask.shape == (4, 4)


def test_path_extraction_branching_and_root():
    # [ROBUST] fails if root is included or sibling is included
    tree = DraftTree(root_token=100)
    n1 = tree.add_node(tree.root_id, 10, 0.7)
    n2 = tree.add_node(n1, 20, 0.6)
    n3 = tree.add_node(tree.root_id, 30, 0.5)
    assert tree.get_path(n2) == [10, 20]
    assert tree.get_path(n3) == [30]
    assert tree.get_path(tree.root_id) == []
    with pytest.raises(ValueError):
        tree.get_path(99)


# ---------------------------------------------------------------------------
# [ROBUST] Exact target-first behaviour
# ---------------------------------------------------------------------------


def test_forced_path_exact_and_callback_traces():
    # [ROBUST] fails if extra sample, wrong parent context, or off-by-one budget
    draft_calls = []
    target_calls = []

    def draft_fn(prefix):
        draft_calls.append(tuple(prefix))
        if prefix[-1] == 100:
            return {10: 1.0}
        if prefix[-1] == 10:
            return {20: 1.0}
        return {99: 1.0}

    def target_fn(prefix):
        target_calls.append(tuple(prefix))
        if prefix[-1] == 100:
            return {10: 1.0}
        if prefix[-1] == 10:
            return {20: 1.0}
        return {77: 1.0}

    decoder = TreeSpeculativeDecoder(
        draft_fn=draft_fn,
        target_prob_fn=target_fn,
        max_tree_nodes=3,
        max_depth=2,
        max_branching=2,
        rng=np.random.default_rng(42),
    )
    prefix = [1, 2, 100]
    accepted, bonus = decoder.step(prefix)
    assert accepted == [10, 20]
    assert bonus == 77
    assert prefix == [1, 2, 100]
    assert draft_calls == [(1, 2, 100), (1, 2, 100, 10)]
    assert target_calls == [(1, 2, 100), (1, 2, 100, 10), (1, 2, 100, 10, 20)]


def test_branching_forces_lower_ranked_child():
    # [ROBUST] fails if decoder prefers highest draft / longest path
    def draft_fn(prefix):
        if prefix[-1] == 100:
            return {10: 0.9, 30: 0.1}
        return {99: 1.0}

    def target_fn(prefix):
        if prefix[-1] == 100:
            return {30: 1.0}
        return {77: 1.0}

    decoder = TreeSpeculativeDecoder(
        draft_fn=draft_fn,
        target_prob_fn=target_fn,
        max_tree_nodes=4,
        max_depth=2,
        max_branching=2,
        rng=np.random.default_rng(0),
    )
    accepted, bonus = decoder.step([1, 2, 100])
    assert accepted == [30]
    assert bonus == 77


def test_first_miss_returns_correction_without_extra_sample():
    # [ROBUST] fails if the rejected draft token 10 is emitted instead of the
    # target's correction token 20. (Extra-draw on the correction path is
    # covered by test_exact_rng_draw_count[correction], not by this test.)
    decoder = TreeSpeculativeDecoder(
        draft_fn=lambda p: {10: 1.0},
        target_prob_fn=lambda p: {20: 1.0},
        max_tree_nodes=3,
        max_depth=2,
        max_branching=2,
        rng=np.random.default_rng(1),
    )
    accepted, bonus = decoder.step([1, 2, 100])
    assert accepted == []
    assert bonus == 20


def test_internal_miss_uses_correct_parent_context():
    # [ROBUST] fails if target callback receives wrong parent context
    target_calls = []

    def target_fn(prefix):
        target_calls.append(tuple(prefix))
        if prefix[-1] == 100:
            return {10: 1.0}
        return {30: 1.0}

    decoder = TreeSpeculativeDecoder(
        draft_fn=lambda p: {10: 1.0} if p[-1] == 100 else {20: 1.0},
        target_prob_fn=target_fn,
        max_tree_nodes=3,
        max_depth=2,
        max_branching=2,
        rng=np.random.default_rng(2),
    )
    accepted, bonus = decoder.step([1, 2, 100])
    assert accepted == [10]
    assert bonus == 30
    assert target_calls == [(1, 2, 100), (1, 2, 100, 10)]


def test_leaf_bonus_is_single_target_sample():
    # [ROBUST] fails if bonus is sampled twice or from wrong context
    decoder = TreeSpeculativeDecoder(
        draft_fn=lambda p: {10: 1.0},
        target_prob_fn=lambda p: {10: 1.0} if p[-1] == 100 else {77: 1.0},
        max_tree_nodes=2,
        max_depth=1,
        max_branching=1,
        rng=np.random.default_rng(3),
    )
    accepted, bonus = decoder.step([1, 2, 100])
    assert accepted == [10]
    assert bonus == 77


def test_zero_budget_candidates_target_only():
    # [ROBUST] fails if budget=1 still calls draft_fn
    def draft_fn(prefix):
        raise AssertionError("draft_fn must not be called when node_budget=1")

    decoder = TreeSpeculativeDecoder(
        draft_fn=draft_fn,
        target_prob_fn=lambda p: {20: 1.0},
        max_tree_nodes=1,
        max_depth=2,
        max_branching=2,
        rng=np.random.default_rng(4),
    )
    accepted, bonus = decoder.step([1, 2, 100])
    assert accepted == []
    assert bonus == 20


def test_max_depth_zero_prevents_children():
    # [ROBUST] fails if depth off-by-one permits a depth-1 child
    def draft_fn(prefix):
        raise AssertionError("draft_fn must not be called when max_depth=0")

    decoder = TreeSpeculativeDecoder(
        draft_fn=draft_fn,
        target_prob_fn=lambda p: {20: 1.0},
        max_tree_nodes=4,
        max_depth=0,
        max_branching=2,
        rng=np.random.default_rng(5),
    )
    accepted, bonus = decoder.step([1, 2, 100])
    assert accepted == []
    assert bonus == 20


def test_max_depth_1_prevents_grandchildren():
    # [ROBUST] fails if max_depth cap is bypassed and depth-2 nodes are built
    def draft_fn(prefix):
        return {10: 0.5, 20: 0.5}

    decoder = TreeSpeculativeDecoder(
        draft_fn=draft_fn,
        target_prob_fn=lambda p: {10: 1.0},
        max_tree_nodes=10,
        max_depth=1,
        max_branching=2,
        rng=np.random.default_rng(20),
    )
    tree = decoder._build_tree([1, 2, 100], 10)
    depths = [n["depth"] for n in tree.snapshot()]
    assert max(depths) <= 1, f"depth cap bypassed; depths={depths}"
    assert tree.node_count <= 3


def test_max_branching_1_limits_siblings():
    # [ROBUST] fails if max_branching cap is bypassed and multiple siblings
    # are inserted under the same parent
    def draft_fn(prefix):
        return {10: 0.5, 20: 0.5}

    decoder = TreeSpeculativeDecoder(
        draft_fn=draft_fn,
        target_prob_fn=lambda p: {10: 1.0},
        max_tree_nodes=6,
        max_depth=3,
        max_branching=1,
        rng=np.random.default_rng(21),
    )
    tree = decoder._build_tree([1, 2, 100], 6)
    snapshot = tree.snapshot()
    for node in snapshot:
        children = [n for n in snapshot if n["parent_id"] == node["id"]]
        assert len(children) <= 1, (
            f"branch cap bypassed at node {node['id']}: {len(children)} children"
        )


def test_root_is_included_in_budget():
    # [ROBUST] fails if the budget excludes the root (cap off-by-one)
    def draft_fn(prefix):
        return {10: 0.9, 20: 0.1}

    decoder = TreeSpeculativeDecoder(
        draft_fn=draft_fn,
        target_prob_fn=lambda p: {10: 1.0},
        max_tree_nodes=3,
        max_depth=3,
        max_branching=2,
        rng=np.random.default_rng(22),
    )
    tree = decoder._build_tree([1, 2, 100], 3)
    assert tree.node_count == 3


def test_siblings_not_independently_accepted():
    # [ROBUST] fails if decoder emits tokens from multiple sibling branches
    def draft_fn(prefix):
        return {10: 0.5, 30: 0.5}

    def target_fn(prefix):
        if prefix[-1] == 100:
            return {10: 1.0}
        return {77: 1.0}

    decoder = TreeSpeculativeDecoder(
        draft_fn=draft_fn,
        target_prob_fn=target_fn,
        max_tree_nodes=4,
        max_depth=2,
        max_branching=2,
        rng=np.random.default_rng(23),
    )
    accepted, bonus = decoder.step([1, 2, 100])
    assert accepted == [10]
    assert bonus == 77
    assert 30 not in accepted


def test_stochastic_correction_samples_target_only():
    # [ROBUST] repurposed from the former redundant test_target_token_outside_draft_support.
    # When the target samples a token outside the draft support, that token is
    # returned as the correction (never the draft token 10). Uses a stochastic
    # target so the correction path is exercised through the categorical
    # sampler rather than a point mass.
    def target_fn(prefix):
        return {20: 0.5, 30: 0.5}

    decoder = TreeSpeculativeDecoder(
        draft_fn=lambda p: {10: 1.0},
        target_prob_fn=target_fn,
        max_tree_nodes=3,
        max_depth=2,
        max_branching=2,
        seed=42,
    )
    seen = set()
    for _ in range(100):
        accepted, bonus = decoder.step([1, 2, 100])
        assert accepted == []
        assert bonus in (20, 30)
        seen.add(bonus)
    # Both target tokens should appear across 100 trials of a 50/50 target.
    assert seen == {20, 30}


def test_zero_probability_draft_child_is_omitted():
    # [ROBUST] fails if zero-weight draft entries are inserted unguarded
    # (math.log(0) raises). Does NOT catch epsilon-smoothing mutation — see
    # Not-tested block at the bottom of this file.
    def draft_fn(prefix):
        if prefix[-1] == 100:
            return {10: 0.0, 20: 1.0}
        return {99: 1.0}

    decoder = TreeSpeculativeDecoder(
        draft_fn=draft_fn,
        target_prob_fn=lambda p: {20: 1.0} if p[-1] == 100 else {77: 1.0},
        max_tree_nodes=3,
        max_depth=2,
        max_branching=2,
        rng=np.random.default_rng(7),
    )
    accepted, bonus = decoder.step([1, 2, 100])
    assert accepted == [20]
    assert bonus == 77


def test_zero_mass_target_token_never_sampled():
    # [ROBUST] fails if _validate_target_distribution rejects a zero entry
    # when total mass is positive (contract permits zero entries), or if a
    # zero-mass token is emitted as first token of a step.
    def target_fn(prefix):
        return {10: 0.5, 20: 0.5, 99: 0.0}

    decoder = TreeSpeculativeDecoder(
        draft_fn=lambda p: {10: 1.0},
        target_prob_fn=target_fn,
        max_tree_nodes=2,
        max_depth=1,
        max_branching=1,
        seed=42,
    )
    for _ in range(200):
        acc, bonus = decoder.step([1, 2, 100])
        assert 99 not in acc
        assert bonus != 99


# ---------------------------------------------------------------------------
# [ROBUST] Distribution oracle
# ---------------------------------------------------------------------------


def test_distribution_oracle_first_and_second_token():
    # [ROBUST] fails on biased longest selection, independent sibling acceptance,
    # or residual double sampling
    def draft_fn(prefix):
        last = prefix[-1]
        if last == 100:
            return {10: 0.1, 30: 0.9}
        if last == 10:
            return {20: 1.0}
        if last == 30:
            return {40 + i: 1.0 for i in range(10)}
        return {99: 1.0}

    def target_fn(prefix):
        last = prefix[-1]
        if last == 100:
            return {10: 0.2, 30: 0.3, 99: 0.5}
        if last == 10:
            return {20: 0.6, 77: 0.4}
        if last == 30:
            return {40: 0.7, 88: 0.3}
        return {999: 1.0}

    decoder = TreeSpeculativeDecoder(
        draft_fn=draft_fn,
        target_prob_fn=target_fn,
        max_tree_nodes=3,
        max_depth=2,
        max_branching=2,
        seed=123,
    )
    n = 20000
    first_counts = {10: 0, 30: 0, 99: 0}
    second_given_10 = {20: 0, 77: 0}
    second_given_30 = {40: 0, 88: 0}
    for _ in range(n):
        accepted, bonus = decoder.step([1, 2, 100])
        emitted = accepted + [bonus]
        assert len(emitted) in (1, 2)
        first = emitted[0]
        first_counts[first] += 1
        if first == 10:
            assert len(emitted) == 2
            second_given_10[emitted[1]] += 1
        elif first == 30:
            assert len(emitted) == 2
            second_given_30[emitted[1]] += 1
        else:
            assert len(emitted) == 1

    tol = 0.02
    assert abs(first_counts[10] / n - 0.2) < tol
    assert abs(first_counts[30] / n - 0.3) < tol
    assert abs(first_counts[99] / n - 0.5) < tol

    total_10 = sum(second_given_10.values())
    assert abs(second_given_10[20] / total_10 - 0.6) < tol
    assert abs(second_given_10[77] / total_10 - 0.4) < tol

    total_30 = sum(second_given_30.values())
    assert abs(second_given_30[40] / total_30 - 0.7) < tol
    assert abs(second_given_30[88] / total_30 - 0.3) < tol


def test_step_boundary_first_token_law():
    # [ROBUST] fails if target law is not preserved across step boundaries
    def draft_fn(prefix):
        return {10: 0.5, 20: 0.5}

    def target_fn(prefix):
        return {10: 0.5, 20: 0.5}

    decoder = TreeSpeculativeDecoder(
        draft_fn=draft_fn,
        target_prob_fn=target_fn,
        max_tree_nodes=3,
        max_depth=2,
        max_branching=2,
        seed=999,
    )
    n = 5000
    counts = {10: 0, 20: 0}
    for _ in range(n):
        acc1, bonus1 = decoder.step([1, 2, 100])
        emitted1 = acc1 + [bonus1]
        new_prefix = [1, 2, 100] + emitted1
        acc2, bonus2 = decoder.step(new_prefix)
        emitted2 = acc2 + [bonus2]
        assert emitted2[0] in (10, 20)
        counts[emitted2[0]] += 1
    tol = 0.03
    assert abs(counts[10] / n - 0.5) < tol
    assert abs(counts[20] / n - 0.5) < tol


# ---------------------------------------------------------------------------
# [ROBUST] Numerical stability
# ---------------------------------------------------------------------------


def test_extreme_finite_draft_weights():
    # [ROBUST] fails if raw normalization overflows (1e308 + 1e308 -> inf)
    def draft_fn(prefix):
        return {10: 1e308, 20: 1e308}

    decoder = TreeSpeculativeDecoder(
        draft_fn=draft_fn,
        target_prob_fn=lambda p: {10: 1.0},
        max_tree_nodes=3,
        max_depth=2,
        max_branching=2,
        seed=42,
    )
    tree = decoder._build_tree([1, 2, 100], 3)
    snapshot = tree.snapshot()
    assert tree.node_count == 3
    tokens = [n["token"] for n in snapshot]
    assert 10 in tokens and 20 in tokens


def test_tiny_positive_draft_weight():
    # [ROBUST] fails if log-space normalization underflows tiny weight to 0
    # before math.log, or if the tiny-probability child cannot be stored.
    # max_depth=1 isolates sibling insertion from cumulative-prob scheduling.
    def draft_fn(prefix):
        return {10: 5e-324, 20: 1e308}

    decoder = TreeSpeculativeDecoder(
        draft_fn=draft_fn,
        target_prob_fn=lambda p: {10: 1.0},
        max_tree_nodes=3,
        max_depth=1,
        max_branching=2,
        seed=42,
    )
    tree = decoder._build_tree([1, 2, 100], 3)
    tokens = [n["token"] for n in tree.snapshot()]
    assert 10 in tokens and 20 in tokens
    assert tree.node_count == 3


# ---------------------------------------------------------------------------
# [ROBUST] Tree API contract
# ---------------------------------------------------------------------------


def test_add_node_rejects_probability_above_one():
    # [ROBUST] fails if prob > 1.0 is accepted via the public API
    tree = DraftTree(root_token=100)
    with pytest.raises(ValueError, match="prob must be <= 1"):
        tree.add_node(0, 10, 1.5)
    with pytest.raises(ValueError, match="prob must be <= 1"):
        tree.add_node(0, 20, 2.0)


def test_add_node_rejects_zero_probability():
    # [ROBUST] fails if prob == 0 is accepted via the public API
    tree = DraftTree(root_token=100)
    with pytest.raises(ValueError, match="zero-weight children must be omitted"):
        tree.add_node(0, 10, 0.0)


def test_numpy_real_weights_supported():
    # [ROBUST] fails if np.float32 / np.float64 are rejected as non-real
    tree = DraftTree(root_token=100)
    assert tree.add_node(0, 10, np.float32(0.5)) == 1
    assert tree.add_node(0, 20, np.float64(0.4)) == 2


def test_duplicate_sibling_token_rejected():
    # [ROBUST] fails if duplicate sibling token is allowed
    tree = DraftTree(root_token=100)
    tree.add_node(tree.root_id, 10, 0.5)
    with pytest.raises(ValueError):
        tree.add_node(tree.root_id, 10, 0.5)


# ---------------------------------------------------------------------------
# [ROBUST] Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_target",
    [
        {10: 0.5},
        {10: 1.1},
        {10: float("nan")},
        {10: float("inf")},
        {10: -0.1},
        {10: 0.0},
        {},
    ],
)
def test_target_validation_rejects_invalid_distributions(bad_target):
    # [ROBUST] fails if invalid target distribution is accepted
    decoder = TreeSpeculativeDecoder(
        draft_fn=lambda p: {10: 1.0},
        target_prob_fn=lambda p: bad_target,
        max_tree_nodes=3,
        max_depth=2,
        max_branching=2,
        rng=np.random.default_rng(10),
    )
    with pytest.raises(ValueError):
        decoder.step([1, 2, 100])


def test_draft_validation_rejects_invalid_distributions():
    # [ROBUST] fails if malformed draft distribution is accepted
    for bad in [{}, {10: 0.0}, {10: float("nan")}, {10: -1.0}]:
        decoder = TreeSpeculativeDecoder(
            draft_fn=lambda p, bad=bad: bad,
            target_prob_fn=lambda p: {10: 1.0},
            max_tree_nodes=3,
            max_depth=2,
            max_branching=2,
            rng=np.random.default_rng(11),
        )
        with pytest.raises(ValueError):
            decoder.step([1, 2, 100])


def test_invalid_prefix_value_rejected():
    # [ROBUST] fails if empty or negative-integer prefix is accepted
    decoder = TreeSpeculativeDecoder(
        draft_fn=lambda p: {10: 1.0},
        target_prob_fn=lambda p: {10: 1.0},
        max_tree_nodes=3,
        max_depth=2,
        max_branching=2,
        rng=np.random.default_rng(12),
    )
    with pytest.raises(ValueError):
        decoder.step([])
    with pytest.raises(ValueError):
        decoder.step([1, 2, -1])


def test_invalid_prefix_type_rejected():
    # [ROBUST] fails if non-sequence or non-integer prefix is accepted
    decoder = TreeSpeculativeDecoder(
        draft_fn=lambda p: {10: 1.0},
        target_prob_fn=lambda p: {10: 1.0},
        max_tree_nodes=3,
        max_depth=2,
        max_branching=2,
        rng=np.random.default_rng(12),
    )
    with pytest.raises(TypeError):
        decoder.step([1, 2, True])
    with pytest.raises(TypeError):
        decoder.step([1, 2, "100"])
    with pytest.raises(TypeError):
        decoder.step("hello")
    with pytest.raises(TypeError):
        decoder.step(None)


def test_invalid_node_budget_value_rejected():
    # [ROBUST] fails if out-of-range per-step budget is accepted
    decoder = TreeSpeculativeDecoder(
        draft_fn=lambda p: {10: 1.0},
        target_prob_fn=lambda p: {10: 1.0},
        max_tree_nodes=3,
        max_depth=2,
        max_branching=2,
        rng=np.random.default_rng(13),
    )
    with pytest.raises(ValueError):
        decoder.step([1, 2, 100], node_budget=0)
    with pytest.raises(ValueError):
        decoder.step([1, 2, 100], node_budget=4)


def test_invalid_node_budget_type_rejected():
    # [ROBUST] fails if non-integer per-step budget is accepted
    decoder = TreeSpeculativeDecoder(
        draft_fn=lambda p: {10: 1.0},
        target_prob_fn=lambda p: {10: 1.0},
        max_tree_nodes=3,
        max_depth=2,
        max_branching=2,
        rng=np.random.default_rng(13),
    )
    with pytest.raises(TypeError):
        decoder.step([1, 2, 100], node_budget=True)
    with pytest.raises(TypeError):
        decoder.step([1, 2, 100], node_budget=1.5)


def test_callback_exceptions_propagate():
    # [ROBUST] fails if callback errors are silently swallowed
    def draft_raises(prefix):
        raise RuntimeError("draft boom")

    decoder = TreeSpeculativeDecoder(
        draft_fn=draft_raises,
        target_prob_fn=lambda p: {10: 1.0},
        max_tree_nodes=3,
        max_depth=2,
        max_branching=2,
        rng=np.random.default_rng(14),
    )
    with pytest.raises(RuntimeError, match="draft boom"):
        decoder.step([1, 2, 100])

    def target_raises(prefix):
        raise RuntimeError("target boom")

    decoder2 = TreeSpeculativeDecoder(
        draft_fn=lambda p: {10: 1.0},
        target_prob_fn=target_raises,
        max_tree_nodes=3,
        max_depth=2,
        max_branching=2,
        rng=np.random.default_rng(15),
    )
    with pytest.raises(RuntimeError, match="target boom"):
        decoder2.step([1, 2, 100])


def test_callback_failure_after_acceptance():
    # [ROBUST] fails if failure after partial acceptance silently commits
    calls = [0]

    def target_fn(prefix):
        calls[0] += 1
        if calls[0] >= 2:
            raise RuntimeError("target fails after first accept")
        return {10: 1.0}

    decoder = TreeSpeculativeDecoder(
        draft_fn=lambda p: {10: 1.0} if p[-1] == 100 else {20: 1.0},
        target_prob_fn=target_fn,
        max_tree_nodes=3,
        max_depth=2,
        max_branching=1,
        seed=42,
    )
    with pytest.raises(RuntimeError, match="target fails after first accept"):
        decoder.step([1, 2, 100])


# ---------------------------------------------------------------------------
# [ROBUST] Reproducibility
# ---------------------------------------------------------------------------


def test_same_seed_reproduces_outputs():
    # [ROBUST] fails if RNG is non-deterministic or global
    def draft_fn(prefix):
        return {10: 0.5, 20: 0.5}

    def target_fn(prefix):
        return {10: 0.5, 20: 0.5}

    def run(seed):
        dec = TreeSpeculativeDecoder(
            draft_fn=draft_fn,
            target_prob_fn=target_fn,
            max_tree_nodes=3,
            max_depth=2,
            max_branching=2,
            seed=seed,
        )
        out = []
        prefix = [1, 2, 100]
        for _ in range(10):
            acc, bonus = dec.step(prefix)
            emitted = acc + [bonus]
            out.extend(emitted)
            prefix = prefix + emitted
        return out

    assert run(7) == run(7)


def test_different_seeds_matter_on_nondegenerate_distribution():
    # [ROBUST] fails if seed is ignored
    def draft_fn(prefix):
        return {10: 0.5, 20: 0.5}

    def target_fn(prefix):
        return {10: 0.5, 20: 0.5}

    def run(seed):
        dec = TreeSpeculativeDecoder(
            draft_fn=draft_fn,
            target_prob_fn=target_fn,
            max_tree_nodes=3,
            max_depth=2,
            max_branching=2,
            seed=seed,
        )
        out = []
        prefix = [1, 2, 100]
        for _ in range(100):
            acc, bonus = dec.step(prefix)
            emitted = acc + [bonus]
            out.extend(emitted)
            prefix = prefix + emitted
        return out

    assert run(1) != run(2)


@pytest.mark.parametrize(
    "mode,expected_draws,expected",
    [
        ("correction", 1, ([], 20)),
        ("bonus", 2, ([10], 77)),
    ],
)
def test_exact_rng_draw_count(mode, expected_draws, expected):
    # [ROBUST] fails if extra RNG draws are consumed on either path
    seed = 42
    if mode == "correction":
        draft_fn = lambda p: {10: 1.0}
        target_fn = lambda p: {20: 1.0}
    else:
        draft_fn = lambda p: {10: 1.0}
        target_fn = lambda p: {10: 1.0} if p[-1] == 100 else {77: 1.0}

    decoder = TreeSpeculativeDecoder(
        draft_fn=draft_fn,
        target_prob_fn=target_fn,
        max_tree_nodes=2,
        max_depth=1,
        max_branching=1,
        seed=seed,
    )
    accepted, bonus = decoder.step([1, 2, 100])
    assert (accepted, bonus) == expected

    reference = np.random.default_rng(seed)
    for _ in range(expected_draws):
        reference.random()
    assert decoder.rng.random() == reference.random()


def test_mapping_order_independence():
    # [ROBUST] fails if dict insertion order affects sampling
    def run(order):
        draft = {order[0]: 0.5, order[1]: 0.5}
        target = {order[0]: 0.5, order[1]: 0.5}
        decoder = TreeSpeculativeDecoder(
            draft_fn=lambda p, d=draft: d,
            target_prob_fn=lambda p, t=target: t,
            max_tree_nodes=3,
            max_depth=2,
            max_branching=2,
            seed=42,
        )
        prefix = [1, 2, 100]
        out = []
        for _ in range(20):
            acc, bonus = decoder.step(prefix)
            emitted = acc + [bonus]
            out.extend(emitted)
            prefix = prefix + emitted
        return out

    assert run((10, 20)) == run((20, 10))


def test_tree_not_reused_across_requests():
    # [ROBUST] fails if stale tree state leaks between independent calls,
    # even when the two requests have genuinely different prefixes and
    # produce different draft trees and different accepted paths.
    contexts = []

    def draft_fn(prefix):
        contexts.append(tuple(prefix))
        if prefix[-1] == 100:
            return {10: 1.0}
        if prefix[-1] == 200:
            return {20: 1.0}
        return {99: 1.0}

    def target_fn(prefix):
        if prefix[-1] == 100:
            return {10: 1.0}
        if prefix[-1] == 200:
            return {20: 1.0}
        return {77: 1.0}

    decoder = TreeSpeculativeDecoder(
        draft_fn=draft_fn,
        target_prob_fn=target_fn,
        max_tree_nodes=2,
        max_depth=1,
        max_branching=1,
        seed=42,
    )
    acc1, bonus1 = decoder.step([1, 2, 100])
    acc2, bonus2 = decoder.step([1, 2, 200])
    assert acc1 == [10]
    assert bonus1 == 77
    assert acc2 == [20]
    assert bonus2 == 77
    assert contexts == [(1, 2, 100), (1, 2, 200)]


# ---------------------------------------------------------------------------
# [ROBUST] Scheduling (priority order)
# ---------------------------------------------------------------------------


def test_scheduler_not_breadth_first():
    # [ROBUST] fails if heap priority is parent depth (breadth-first).
    # Cumulative: root->10 (0.5) then tie-break picks 20 over 30 by path tuple;
    # tree becomes [100, 10, 20, 30]. Breadth-first would give [100, 10, 30, 20].
    # Note: does NOT distinguish path-tuple tie-break from token-id tie-break;
    # see Not-tested block.
    def draft_fn(prefix):
        last = prefix[-1]
        if last == 100:
            return {10: 0.5, 30: 0.5}
        if last == 10:
            return {20: 1.0}
        if last == 30:
            return {40: 1.0}
        return {99: 1.0}

    # max_depth=2 prevents 20's child 99 (cumulative 0.5, path (10,20,99))
    # from tying with 30 (cumulative 0.5, path (30,)) and winning lexicographically.

    decoder = TreeSpeculativeDecoder(
        draft_fn=draft_fn,
        target_prob_fn=lambda p: {10: 1.0},
        max_tree_nodes=4,
        max_depth=2,
        max_branching=2,
        seed=16,
    )
    tree = decoder._build_tree([1, 2, 100], 4)
    tokens = [n["token"] for n in tree.snapshot()]
    assert tokens == [100, 10, 20, 30], f"got {tokens}"


def test_scheduler_cumulative_beats_local_probability():
    # [ROBUST] fails if heap priority uses local prob instead of cumulative.
    # Cum: root->30 (0.5) > root->10->20 (0.45); 30 selected before 20.
    # Local: 20 local 0.9 > 30 local 0.5; 20 selected before 30.
    def draft_fn(prefix):
        last = prefix[-1]
        if last == 100:
            return {10: 0.5, 30: 0.5}
        if last == 10:
            return {20: 0.9, 21: 0.1}
        if last == 30:
            return {40: 1.0}
        return {99: 1.0}

    decoder = TreeSpeculativeDecoder(
        draft_fn=draft_fn,
        target_prob_fn=lambda p: {10: 1.0},
        max_tree_nodes=3,
        max_depth=2,
        max_branching=2,
        seed=16,
    )
    tree = decoder._build_tree([1, 2, 100], 3)
    tokens = [n["token"] for n in tree.snapshot()]
    assert tokens == [100, 10, 30], f"expected cumulative schedule; got {tokens}"


def test_changing_override_across_consecutive_calls():
    # [ROBUST] fails if per-step budget override is ignored or state leaks
    def draft_fn(prefix):
        return {10: 1.0}

    def target_fn(prefix):
        return {10: 1.0} if prefix[-1] == 100 else {77: 1.0}

    decoder = TreeSpeculativeDecoder(
        draft_fn=draft_fn,
        target_prob_fn=target_fn,
        max_tree_nodes=3,
        max_depth=2,
        max_branching=2,
        rng=np.random.default_rng(17),
    )
    acc1, bonus1 = decoder.step([1, 2, 100], node_budget=1)
    assert acc1 == []
    assert bonus1 == 10
    acc2, bonus2 = decoder.step([1, 2, 100], node_budget=3)
    assert acc2 == [10]
    assert bonus2 == 77


# ---------------------------------------------------------------------------
# [ROBUST] Caller-side ownership
# ---------------------------------------------------------------------------


def test_input_mutation_defense():
    # [ROBUST] fails if caller prefix or callback dicts are mutated, or if a
    # callback mutation contaminates the context received by a later callback.
    #
    # The target map is intentionally chosen so that its total is within
    # TARGET_SUM_TOL of 1.0 but is not exactly 1.0; this forces the
    # normalization branch inside _validate_target_distribution to execute,
    # exposing any in-place normalization bug. The draft map remains a
    # genuinely unnormalized draft distribution to cover that path too.
    draft_map = {10: 0.3, 20: 0.6}  # sums to 0.9 — genuinely unnormalized
    target_map = {10: 0.500000005, 20: 0.5}  # triggers normalization path

    seen_draft = []
    seen_target = []

    def draft_fn(prefix):
        seen_draft.append(list(prefix))  # copy before mutation
        prefix.append(999)  # attempt to mutate received context
        return draft_map

    def target_fn(prefix):
        seen_target.append(list(prefix))  # copy before mutation
        prefix.append(999)
        return target_map

    decoder = TreeSpeculativeDecoder(
        draft_fn=draft_fn,
        target_prob_fn=target_fn,
        max_tree_nodes=3,
        max_depth=2,
        max_branching=2,
        seed=42,
    )
    prefix = [1, 2, 100]
    decoder.step(prefix)
    assert prefix == [1, 2, 100]
    assert draft_map == {10: 0.3, 20: 0.6}
    assert target_map == {10: 0.500000005, 20: 0.5}
    # No callback context should contain the 999 that a previous callback
    # appended: each callback call receives a fresh copy of its context.
    for ctx in seen_draft:
        assert 999 not in ctx, f"draft context contaminated: {ctx}"
    for ctx in seen_target:
        assert 999 not in ctx, f"target context contaminated: {ctx}"


# ---------------------------------------------------------------------------
# [CONTRACT] Public interface
# ---------------------------------------------------------------------------


def test_step_returns_native_python_types():
    # [CONTRACT] fails if numpy scalars leak through public API
    decoder = TreeSpeculativeDecoder(
        draft_fn=lambda p: {10: 1.0},
        target_prob_fn=lambda p: {10: 1.0},
        max_tree_nodes=3,
        max_depth=2,
        max_branching=2,
        rng=np.random.default_rng(19),
    )
    accepted, bonus = decoder.step([1, 2, 100])
    assert isinstance(accepted, list)
    assert all(isinstance(t, int) and not isinstance(t, bool) for t in accepted)
    assert isinstance(bonus, int) and not isinstance(bonus, bool)


def test_draft_tree_root_contract():
    # [CONTRACT] fails if root_id or root_token contract changes
    tree = DraftTree(root_token=100)
    assert tree.root_id == 0
    assert tree.root_token == 100
    assert tree.node_count == 1
    assert tree.get_path(tree.root_id) == []


def test_conflicting_seed_and_rng_rejected():
    # [CONTRACT] fails if both seed and rng are accepted
    with pytest.raises(ValueError):
        TreeSpeculativeDecoder(
            draft_fn=lambda p: {10: 1.0},
            target_prob_fn=lambda p: {10: 1.0},
            rng=np.random.default_rng(0),
            seed=1,
        )


# ---------------------------------------------------------------------------
# PROPERTY: for any directed tree and any target distributions, the first
# emitted token has the target law conditional on the prefix and the prebuilt
# tree. For exact rational tiny cases, enumerate categorical intervals with
# a deterministic sampler seam. For larger cases, use a fixed-seed Monte
# Carlo with declared tolerance and sample size.
#
# Hypothesis strategies (documented even if the dependency is unavailable):
# - trees: choose parent in [0, i-1] for each new node i, ensuring unique
#   sibling tokens; depth and branching within caps.
# - distributions: choose finite nonnegative integer weights with positive
#   total, normalize; reject empty or all-zero.
# - prefixes: nonempty lists of nonnegative integers.
# ---------------------------------------------------------------------------

# Not tested (and why):
# - Real transformer KV-cache execution and prefix attention: this is a CPU
#   reference simulator; the local tree mask is not a complete prefix KV mask.
# - Measured speedup or GPU latency: no hardware kernels or timing evidence.
# - EOS semantics: caller handles stopping; no EOS token is special-cased.
# - Adaptive feedback controller: scheduling is caller-driven via node_budget;
#   no automatic increase/decrease state machine is implemented.
# - Ratio-based rejection sampling: deliberately replaced by target-first
#   sampling; no proposal law for correlated siblings is implemented.
# - Distribution law at depth-2 with distributional target: only deterministic
#   point-mass tests exercise descent-then-bonus; extending to a distribution
#   test would require a multi-branch tree designed to keep emitted length ≤2.
# - Hypothesis property tests executed: dependency may be unavailable; the
#   strategy is documented above.
# - Epsilon-smoothing mutation on zero-weight draft entries: the zero-weight
#   test catches "include zero mass unguarded" (log(0) error) but not
#   "include zero mass with epsilon smoothing", which changes tree shape
#   without changing emitted law for the tested cases.
# - Heap tie-break path-tuple vs token-id: current scheduler tests do not
#   distinguish these two tie-break orders.
# - Float64 non-representability rejection paths (positive weights that
#   underflow to 0.0, or weights that overflow float64): the implementation
#   rejects these with ValueError, but no submitted test exercises those
#   specific conversion edges. Manual probes during review confirmed the
#   behaviour; a regression test would be a worthwhile addition.
