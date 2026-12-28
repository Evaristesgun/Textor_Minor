#!/usr/bin/env python
# coding: utf-8
"""Checks and the November 23 experiment for next_token.py.

Run from the repository root (or from anywhere, giving the path):

    python test.py

Needs NumPy and PyTorch (for the Autograd checks). Every section prints
its measured values. A failing
section is reported and the remaining sections still run; the script
exits with status 1 if anything failed and 0 if everything passed.
"""

import sys
import traceback

import numpy as np
import torch
import math
import torch.nn.functional as F
import next_token as nt


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def scaled_error(g, f):
    """max |g - f| / max(1, |g|, |f|) over all entries."""
    g, f = np.asarray(g, dtype=float), np.asarray(f, dtype=float)
    return np.max(np.abs(g - f) / np.maximum(1.0, np.maximum(np.abs(g), np.abs(f))))


def expect_value_error(func, *args):
    try:
        func(*args)
    except ValueError:
        return
    raise AssertionError(f"{func.__name__}{tuple(np.shape(a) for a in args)}: expected ValueError")


# ------------------------------------------------------------------
# Data for the November 23 experiment
# ------------------------------------------------------------------

TRANSITION = np.array([
    [0.08, 0.68, 0.24],
    [0.12, 0.16, 0.72],
    [0.67, 0.25, 0.08]
], dtype=np.float64)


def generate_sequences(n, seed):
    # Sampling convention from the specification: one integers(3, size=n)
    # call for the first tokens; then for t = 1..4 one random((n, 1)) draw u,
    # and token[s, t] is the number of the first two cumulative probabilities
    # of transition row token[s, t-1] that are <= u[s].
    rng = np.random.default_rng(seed)
    S = np.zeros((n, 5), dtype=np.int64)
    S[:, 0] = rng.integers(0, 3, size=n)
    for t in range(1, 5):
        u = rng.random((n, 1))
        cutoffs = np.cumsum(TRANSITION[S[:, t - 1]], axis=1)[:, :-1]
        S[:, t] = (cutoffs <= u).sum(axis=1)
    return S


def prepare_data(S):
    # One-hot inputs; the four positions of each row become rows of X.
    S1, S2 = S[:, :-1], S[:, 1:]
    X = np.eye(3, dtype=np.float64)[S1].reshape(-1, 3)
    y = S2.reshape(-1)
    return X, y


# ------------------------------------------------------------------
# shift_tokens
# ------------------------------------------------------------------

def test_shift_tokens():
    X1, X2 = nt.shift_tokens(np.array([[0, 2, 1, 0], [2, 1, 0, 2]]))
    assert np.array_equal(X1, [[0, 2, 1], [2, 1, 0]])
    assert np.array_equal(X2, [[2, 1, 0], [1, 0, 2]])

    X1, X2 = nt.shift_tokens(np.array([[1, 2]]))
    assert np.array_equal(X1, [[1]]) and np.array_equal(X2, [[2]])

    expect_value_error(nt.shift_tokens, np.array([[0]]))                  # L < 2
    expect_value_error(nt.shift_tokens, np.zeros((0, 3), dtype=np.int64))  # B = 0
    expect_value_error(nt.shift_tokens, np.array([0, 1, 2]))               # not 2-D
    print("alignment, single-token row and ValueError cases checked")


# ------------------------------------------------------------------
# position_nll (logits first, targets second), including the C2 regression
# ------------------------------------------------------------------

def test_position_nll():
    # Original November 23 check: hand-computed loss log(24)/3.
    M = np.array([
        [1, 1, 2],
        [1, 2, 1],
        [1, 2, 3]
    ], dtype=float)
    logM = np.log(M)
    X1, X2 = nt.shift_tokens(np.array([[0, 2, 1, 0]]))
    Z = logM[X1]                      # rows of log M at inputs (0, 2, 1), shape (1, 3, 3)
    value = nt.position_nll(Z, X2)
    print(f"hand loss            {value:.16f}  expected {np.log(24) / 3:.16f}")
    np.testing.assert_allclose(value, np.log(24) / 3, atol=1e-12, rtol=0)

    # Two sequences, one position each: log(16)/2.
    Z = np.log(np.array([[[1, 3, 4]], [[1, 4, 3]]], dtype=float))
    value = nt.position_nll(Z, np.array([[0], [1]]))
    print(f"two-row loss         {value:.16f}  expected {np.log(16) / 2:.16f}")
    np.testing.assert_allclose(value, np.log(16) / 2, atol=1e-12, rtol=0)

    # Extreme but finite logits.
    value = nt.position_nll(np.array([[[1000.0, 0.0, -1000.0]]]), np.array([[2]]))
    print(f"extreme logits       {value:.16f}  expected 2000")
    np.testing.assert_allclose(value, 2000.0, atol=1e-12, rtol=0)

    # C2 regression: three equal logits at 0 and at 1e20, target [[1]].
    for c in (0.0, 1e20):
        value = nt.position_nll(np.full((1, 1, 3), c), np.array([[1]]))
        print(f"C2 equal logits {c:<6g} {value:.16f}  expected {np.log(3):.16f}")
        np.testing.assert_allclose(value, np.log(3), atol=1e-12, rtol=0)


# ------------------------------------------------------------------
# loss_grad
# ------------------------------------------------------------------

def test_loss_grad():
    # Specification fixture.
    rng = np.random.default_rng(20261123)
    X = rng.normal(size=(5, 2))
    W = rng.normal(size=(2, 3))
    b = rng.normal(size=3)
    y = np.array([2, 0, 2, 1, 2])
    lam = 0.07
    h = 1e-6

    J, dWJ, dbJ = nt.loss_grad(X, y, W, b, lam)

    dWJ_num = np.zeros_like(W)
    dbJ_num = np.zeros_like(b)

    # Numerical gradient with respect to W
    for i in range(W.shape[0]):
        for k in range(W.shape[1]):
            W_plus = W.copy()
            W_minus = W.copy()
            W_plus[i, k] += h
            W_minus[i, k] -= h
            J_plus = nt.loss_grad(X, y, W_plus, b, lam)[0]
            J_minus = nt.loss_grad(X, y, W_minus, b, lam)[0]
            dWJ_num[i, k] = (J_plus - J_minus) / (2 * h)

    # Numerical gradient with respect to b
    for k in range(len(b)):
        b_plus = b.copy()
        b_minus = b.copy()
        b_plus[k] += h
        b_minus[k] -= h
        J_plus = nt.loss_grad(X, y, W, b_plus, lam)[0]
        J_minus = nt.loss_grad(X, y, W, b_minus, lam)[0]
        dbJ_num[k] = (J_plus - J_minus) / (2 * h)

    err_W = scaled_error(dWJ, dWJ_num)
    err_b = scaled_error(dbJ, dbJ_num)
    print(f"largest scaled error  W {err_W:.3e}   b {err_b:.3e}   (limit 1e-7)")
    assert err_W < 1e-7 and err_b < 1e-7

    # Extreme logits: exact loss and gradients.
    J_e, dW_e, db_e = nt.loss_grad(np.array([[1.0]]), np.array([2]),
                                   np.array([[1000.0, 0.0, -1000.0]]), np.zeros(3), 0.0)
    print(f"extreme logits        J = {J_e}, dW = {dW_e.tolist()}, db = {db_e.tolist()}")
    np.testing.assert_allclose(J_e, 2000.0, atol=1e-12, rtol=0)
    assert np.array_equal(dW_e, [[1.0, 0.0, -1.0]]) and np.array_equal(db_e, [1.0, 0.0, -1.0])

    # Permutation and duplication assertions
    order = np.array([2, 0, 1])  # Entry j is the old label of new column j.
    new_y = np.argsort(order)[y]
    perm = nt.loss_grad(X, new_y, W[:, order], b[order], lam)
    dup = nt.loss_grad(np.tile(X, (3, 1)), np.tile(y, 3), W, b, lam)
    for actual, expected in ((perm, (J, dWJ[:, order], dbJ[order])),
                             (dup, (J, dWJ, dbJ))):
        for value, oracle in zip(actual, expected):
            np.testing.assert_allclose(value, oracle, rtol=0, atol=1e-12)
    print("class relabeling and batch duplication leave J, dW, db unchanged")


# ------------------------------------------------------------------
# choose_fit (dicts keyed by the penalty; returns key, W, b)
# ------------------------------------------------------------------

def test_choose_fit():
    fits = {0.0: (np.zeros((2, 2)), np.zeros(2)),
            0.1: (np.ones((2, 2)), np.ones(2))}
    for val, expected in (({0.0: 1.0, 0.1: 1.0}, 0.1),   # exact tie -> larger penalty
                          ({0.0: 0.0, 0.1: 1.0}, 0.0),
                          ({0.0: 1.0, 0.1: 0.0}, 0.1)):
        key, W, b = nt.choose_fit(fits, val)
        assert key == expected, (val, key)
        assert np.array_equal(W, fits[key][0]) and np.array_equal(b, fits[key][1])
    # The tie rule must not depend on dictionary order.
    reversed_fits = dict(reversed(list(fits.items())))
    assert nt.choose_fit(reversed_fits, {0.1: 1.0, 0.0: 1.0})[0] == 0.1
    print("smaller validation NLL wins; exact tie goes to the larger penalty")


# ------------------------------------------------------------------
# November 23 experiment
# ------------------------------------------------------------------

# Numbers recorded in the README and in the worksheet's instructor run.
EXPECTED = {
    "train_nll": {0.0: 0.84085915, 0.1: 0.90268804},       # README, 8 decimals
    "val_nll": {0.0: 1.0185590472, 0.1: 1.0036922407},     # 10 decimals
    "selected_lambda": 0.1,
    "test_nll": 0.9097293347,                              # 10 decimals
    "test_positions": 64,
    "test_errors": 21,
}


def test_experiment():
    S_train = generate_sequences(20, 20261124)
    S_val = generate_sequences(10, 20261125)
    S_test = generate_sequences(16, 20261126)
    X_train, y_train = prepare_data(S_train)
    X_test, y_test = prepare_data(S_test)

    fits = {}
    val = {}
    d = X_train.shape[1]
    K = TRANSITION.shape[0]

    print("Lambda    Train NLL    Validation NLL")
    for lam in (0.0, 0.1):
        W = np.zeros((d, K))
        b = np.zeros(K)
        _, (Wf, bf) = nt.full_gradD(X_train, y_train, W, b, lam)

        Z_train = Wf[S_train[:, :-1]] + bf  # Z_{ijk} = W_{S_{1,ij},k} + b_k
        Z_val = Wf[S_val[:, :-1]] + bf
        train_nll = nt.position_nll(Z_train, S_train[:, 1:])
        val_nll = nt.position_nll(Z_val, S_val[:, 1:])

        fits[lam] = (Wf, bf)
        val[lam] = val_nll
        print(f"{lam:<9.1f} {train_nll:<12.8f} {val_nll:.10f}")

        assert np.isfinite(val_nll)
        assert Wf.shape == (d, K)
        assert bf.shape == (K,)
        np.testing.assert_allclose(Wf.mean(axis=1), 0, atol=1e-12)
        np.testing.assert_allclose(bf.mean(), 0, atol=1e-12)
        np.testing.assert_allclose(train_nll, EXPECTED["train_nll"][lam], atol=5e-9, rtol=0)
        np.testing.assert_allclose(val_nll, EXPECTED["val_nll"][lam], atol=5e-11, rtol=0)

    # Model selection
    lam_best, W_best, b_best = nt.choose_fit(fits, val)
    assert lam_best == EXPECTED["selected_lambda"]
    assert val[lam_best] == min(val.values())

    # Test set evaluation
    Z_test = W_best[S_test[:, :-1]] + b_best
    test_nll = nt.position_nll(Z_test, S_test[:, 1:])
    gap = np.max(np.abs(Z_test - (X_test @ W_best + b_best).reshape(Z_test.shape)))
    errors = int(np.sum(np.argmax(X_test @ W_best + b_best, axis=1) != y_test))
    positions = y_test.size

    print(f"\nSelected lambda = {lam_best}")
    print(f"Test NLL = {test_nll:.10f}")
    print(f"Test errors = {errors} of {positions} ({errors / positions:.4%})")
    print(f"Indexed vs one-hot test logits, largest difference = {gap:.1e}")

    np.testing.assert_allclose(test_nll, EXPECTED["test_nll"], atol=5e-11, rtol=0)
    assert positions == EXPECTED["test_positions"]
    assert errors == EXPECTED["test_errors"]
    assert gap <= 1e-12


# ------------------------------------------------------------------
# tanh hidden layer (P5)
# ------------------------------------------------------------------

def test_tanh_loss_grad():

    # ==========================================
    # Test 1: Dense fixture
    # ==========================================

    X = np.array([
        [0.5, -1.0],
        [1.0, 0.25],
        [-0.75, 0.5]
    ], dtype=np.float64)

    U = np.array([
        [0.2, -0.4, 0.1],
        [0.3, 0.5, -0.2]
    ], dtype=np.float64)

    W = np.array([
        [-0.3, 0.4],
        [0.2, -0.1],
        [0.5, 0.25]
    ], dtype=np.float64)

    y = np.array([1, 0, 1], dtype=np.int64)
    a = np.array([0.1, -0.2, 0.05], dtype=np.float64)
    b = np.array([0.05, -0.15], dtype=np.float64)

    Z, J, dU, da, dW, db = nt.tanh_loss_grad(X, y, U, a, W, b)

    assert Z.shape == (3, 2)
    assert dU.shape == U.shape
    assert da.shape == a.shape
    assert dW.shape == W.shape
    assert db.shape == b.shape

    assert np.ndim(J) == 0
    assert np.isfinite(J)

    for arr in (Z, dU, da, dW, db):
        assert isinstance(arr, np.ndarray)
        assert arr.dtype == np.float64
        assert np.all(np.isfinite(arr))

    np.testing.assert_allclose(
        J, 0.7775990284088571,
        atol=1e-12, rtol=0
    )

    np.testing.assert_allclose(
        Z[0, 0], 0.0822971305734773,
        atol=1e-12, rtol=0
    )

    print("=== Dense fixture ===")
    print("Z =\n", Z)
    print(f"J = {J:.16f}")
    print(f"Z[0, 0] = {Z[0, 0]:.16f}")
    print("Dense fixture passed.")

    # ==========================================
    # Test 2: Centered finite differences
    # ==========================================

    h = 1e-6

    params = [U, a, W, b]
    grads = [dU, da, dW, db]
    names = ["U", "a", "W", "b"]

    print("\n=== Gradient checking ===")

    for q, (name, param, grad) in enumerate(
        zip(names, params, grads)
    ):
        numerical = np.zeros_like(param)

        for idx in np.ndindex(param.shape):

            plus = [p.copy() for p in params]
            minus = [p.copy() for p in params]

            plus[q][idx] += h
            minus[q][idx] -= h

            J_plus = nt.tanh_loss_grad(X, y, *plus)[1]
            J_minus = nt.tanh_loss_grad(X, y, *minus)[1]

            numerical[idx] = (J_plus - J_minus) / (2 * h)

        max_error = scaled_error(grad, numerical)

        print(f"\nGradient block: {name}")
        print("Analytic gradient:\n", grad)
        print("Numerical gradient:\n", numerical)
        print(f"Maximum normalized error: {max_error:.3e}")

        assert max_error < 1e-7, (
            f"Gradient check failed for {name}"
        )

    print("\nAll gradient checks passed.")

    # ==========================================
    # Test 3: Saturated hidden activation
    # ==========================================

    X_sat = np.array([[1.0]], dtype=np.float64)
    U_sat = np.array([[800.0]], dtype=np.float64)
    a_sat = np.array([0.0], dtype=np.float64)
    W_sat = np.array([[1.0, -1.0]], dtype=np.float64)
    b_sat = np.array([0.0, 0.0], dtype=np.float64)
    y_sat = np.array([1], dtype=np.int64)

    Z_sat, J_sat, dU_sat, da_sat, dW_sat, db_sat = (
        nt.tanh_loss_grad(
            X_sat, y_sat, U_sat, a_sat, W_sat, b_sat
        )
    )

    np.testing.assert_allclose(
        Z_sat,
        np.array([[1.0, -1.0]]),
        atol=1e-12, rtol=0
    )

    np.testing.assert_allclose(
        dU_sat,
        np.zeros_like(U_sat),
        atol=1e-12, rtol=0
    )

    np.testing.assert_allclose(
        da_sat,
        np.zeros_like(a_sat),
        atol=1e-12, rtol=0
    )

    assert np.isfinite(J_sat)
    assert np.all(np.isfinite(dW_sat))
    assert np.all(np.isfinite(db_sat))

    print("\n=== Saturation test ===")
    print("Z =", Z_sat)
    print("J =", J_sat)
    print("dU =", dU_sat)
    print("da =", da_sat)
    print("dW =", dW_sat)
    print("db =", db_sat)
    print("Saturation test passed.")

    # ==========================================
    # Test 4: Invalid inputs
    # ==========================================

    print("\n=== Input validation ===")

    invalid_cases = [
        (
            "Label out of range",
            (X, np.array([1, 2, 1], dtype=np.int64),
             U, a, W, b)
        ),
        (
            "Mismatched hidden dimension",
            (X, y, U, a, W[:2, :], b)
        )
    ]

    for name, args in invalid_cases:
        try:
            nt.tanh_loss_grad(*args)
        except ValueError:
            print(f"{name}: passed.")
        else:
            raise AssertionError(
                f"{name}: expected ValueError"
            )

# ------------------------------------------------------------------
# PyTorch tanh hidden layer (Autograd)
# ------------------------------------------------------------------

TORCH_TOL = 1e-12
TORCH_OUTPUT_NAMES = ("Z", "J", "dU", "da", "dW", "db")


def check_torch_outputs(outputs, expected, shapes):
    import torch

    assert isinstance(outputs, (tuple, list)) and len(outputs) == 6
    assert len(expected) == len(shapes) == 6
    errors = []

    for name, actual, oracle, shape in zip(
        TORCH_OUTPUT_NAMES, outputs, expected, shapes
    ):
        assert isinstance(actual, torch.Tensor), name
        assert actual.dtype == torch.float64, name
        assert actual.device.type == "cpu", name
        assert actual.shape == shape, name
        assert not actual.requires_grad, name
        assert actual.grad_fn is None, name
        assert torch.isfinite(actual).all().item(), name

        actual_np = actual.detach().numpy()
        oracle_np = np.asarray(oracle)
        assert actual_np.shape == oracle_np.shape, name
        assert np.all(np.isfinite(oracle_np)), name

        error = np.max(np.abs(actual_np - oracle_np))
        errors.append(error)
        print(f"{name:4s}  max absolute difference = {error:.16e}")

    # Print all six errors before checking the tolerance.
    assert all(error <= TORCH_TOL for error in errors), dict(
        zip(TORCH_OUTPUT_NAMES, errors)
    )


def test_torch_tanh_fixed_batch():
    import torch

    X = np.array([[1, 0], [0, 1], [-1, 1]], dtype=np.float64)
    U = np.array([[0.25, -0.5], [0.5, 0.25]], dtype=np.float64)
    W = np.array([[1, -1], [0.5, 0.75]], dtype=np.float64)
    y = np.array([1, 0, 1], dtype=np.int64)
    a = np.array([0, 0.1], dtype=np.float64)
    b = np.array([0.2, -0.1], dtype=np.float64)

    args = (X, y, U, a, W, b)
    inputs = tuple(torch.tensor(v, device="cpu") for v in args)
    snapshots = tuple(v.clone() for v in inputs)
    expected = nt.tanh_loss_grad(*args)
    shapes = ((3, 2), (), (2, 2), (2,), (2, 2), (2,))

    print(f"PyTorch {torch.__version__}; absolute tolerance {TORCH_TOL:.0e}")
    for call in (1, 2):
        print(f"\n=== Fixed batch: call {call} ===")
        outputs = nt.torch_tanh_loss_grad(*inputs)
        check_torch_outputs(outputs, expected, shapes)

        for actual, original in zip(inputs, snapshots):
            assert torch.equal(actual, original)
            assert actual.dtype == original.dtype
            assert actual.device == original.device
            assert actual.layout == original.layout
            assert not actual.requires_grad
            assert actual.grad is None
        print("Caller tensors unchanged.")

        if call == 1:
            first_outputs = outputs
            first_snapshots = tuple(v.clone() for v in outputs)
        else:
            for actual, original in zip(first_outputs, first_snapshots):
                assert torch.equal(actual, original), "First-call output changed"
            print("First-call outputs unchanged after second call.")


def torch_smallest_batch_inputs():
    import torch

    X = torch.zeros((1, 1), dtype=torch.float64, device="cpu")
    y = torch.tensor([1], dtype=torch.int64, device="cpu")
    U = torch.zeros((1, 1), dtype=torch.float64, device="cpu")
    a = torch.zeros((1,), dtype=torch.float64, device="cpu")
    W = torch.zeros((1, 2), dtype=torch.float64, device="cpu")
    b = torch.zeros((2,), dtype=torch.float64, device="cpu")
    return X, y, U, a, W, b


def test_torch_tanh_smallest_batch():
    inputs = torch_smallest_batch_inputs()
    expected = (
        np.zeros((1, 2)),
        np.log(2),
        np.zeros((1, 1)),
        np.zeros((1,)),
        np.zeros((1, 2)),
        np.array([0.5, -0.5]),
    )
    shapes = ((1, 2), (), (1, 1), (1,), (1, 2), (2,))
    outputs = nt.torch_tanh_loss_grad(*inputs)
    check_torch_outputs(outputs, expected, shapes)
    print("Analytical smallest-batch result checked.")


def test_torch_tanh_invalid_inputs():
    import torch

    X, y, U, a, W, b = torch_smallest_batch_inputs()
    invalid_cases = (
        ("Label out of range", (X, torch.tensor([2], dtype=torch.int64,
                                                device="cpu"), U, a, W, b)),
        ("Invalid float32 U", (X, y, U.to(torch.float32), a, W, b)),
    )
    for name, args in invalid_cases:
        expect_value_error(nt.torch_tanh_loss_grad, *args)
        print(f"{name}: ValueError correctly raised.")

def test_embed_inputs():
    # Test 1: Standard case
    X = torch.tensor([
        [2, 0],
        [1, 2]
    ], dtype=torch.int64)
    
    E = torch.tensor([
        [1, 2],
        [-1, 3],
        [4, 0]
    ], dtype=torch.float64)
    
    P = torch.tensor([
        [0, 1],
        [2, -2],
        [7, 7]
    ], dtype=torch.float64)
    
    expected = torch.tensor([
        [[4, 1], [3, 0]],
        [[-1, 4], [6, -2]]
    ], dtype=torch.float64)
    
    # Test 2: Boundary case
    X_min = torch.tensor([[0]], dtype=torch.int64)
    E_min = torch.tensor([[8]], dtype=torch.float64)
    P_min = torch.tensor([[-8]], dtype=torch.float64)
    expected_min = torch.zeros((1, 1, 1), dtype=torch.float64)
    
    valid_cases = [
        (X, E, P, expected),
        (X_min, E_min, P_min, expected_min)
    ]
    
    # Tests 3-6: Invalid inputs
    invalid_cases = [
        ("Negative ID", torch.tensor([[-1, 0], [1, 2]], dtype=torch.int64), E, P),
        ("ID out of range", torch.tensor([[3, 0], [1, 2]], dtype=torch.int64), E, P),
        ("T > L", X, E, P[:1]),
        ("Wrong dtype", X, E.float(), P)
    ]
    
    # Check valid cases
    for ids, e, p, target in valid_cases:
        before = [x.clone() for x in (ids, e, p)]
    
        H = nt.embed_inputs(ids, e, p)
    
        # Check exact values, shape, dtype and device
        torch.testing.assert_close(H, target, rtol=0, atol=0)
    
        # Check unchanged inputs
        for x, original in zip((ids, e, p), before):
            torch.testing.assert_close(x, original, rtol=0, atol=0)
    
    # Check invalid cases
    for name, ids, e, p in invalid_cases:
        try:
            nt.embed_inputs(ids, e, p)
        except ValueError:
            pass
        else:
            raise AssertionError(f"{name}: expected ValueError")
    
    print("All 6 tests passed.")

def test_embedding_grad():
    """Test the backward pass through nt.embed_inputs."""
    import torch

    X = torch.tensor([
        [2, 0],
        [1, 2]
    ], dtype=torch.int64, device="cpu")

    E = torch.zeros((3, 1), dtype=torch.float64,
                    device="cpu", requires_grad=True)

    P = torch.zeros((3, 1), dtype=torch.float64,
                    device="cpu", requires_grad=True)

    H = nt.embed_inputs(X, E, P)

    J = (H[0, 0, 0] + 2 * H[0, 1, 0] + 3 * H[1, 0, 0] + 4 * H[1, 1, 0]) / 2

    J.backward()

    expected_E = torch.tensor([
        [1],
        [1.5],
        [2.5]
    ], dtype=torch.float64, device="cpu")

    expected_P = torch.tensor([
        [2],
        [3],
        [0]
    ], dtype=torch.float64, device="cpu")

    torch.testing.assert_close(E.grad, expected_E, rtol=0, atol=0)
    torch.testing.assert_close(P.grad, expected_P, rtol=0, atol=0)

def test_causal_attention():
    # Case 1: B=1, T=3, d=4, h=2
    Q0 = torch.tensor([[
        [2, 0, 0, 0],
        [2, 0, 0, 0],
        [2, 0, 0, 0]
    ]], dtype=torch.float64)

    K0 = torch.tensor([[
        [0,           0, 0, 0],
        [math.log(2), 0, 0, 0],
        [math.log(3), 0, 0, 0]
    ]], dtype=torch.float64)

    V0 = torch.tensor([[
        [ 1, 0],
        [ 4, 3],
        [-1, 6]
    ]], dtype=torch.float64)

    # Expected outputs
    A0 = torch.tensor([[
        [1,   0,   0],
        [1/3, 2/3, 0],
        [1/6, 1/3, 1/2]
    ]], dtype=torch.float64)

    Y0 = torch.tensor([[
        [1, 0],
        [3, 2],
        [1, 4]
    ]], dtype=torch.float64)

    # Expected gradient
    DV0J = torch.tensor([[
        [1.5, 1.5],
        [1.0, 1.0],
        [0.5, 0.5]
    ]], dtype=torch.float64)

    # Fresh gradient-tracked leaf tensors
    Q = Q0.clone().requires_grad_(True)
    K = K0.clone().requires_grad_(True)
    V = V0.clone().requires_grad_(True)

    # forward and backward tests
    A, Y = nt.causal_attention(Q, K, V)

    torch.testing.assert_close(A, A0)
    torch.testing.assert_close(Y, Y0)

    J = torch.sum(Y)
    J.backward()

    torch.testing.assert_close(V.grad, DV0J)

    # Check unchanged inputs
    for x, x0 in ((Q, Q0), (K, K0), (V, V0)):
        torch.testing.assert_close(x, x0, rtol=0, atol=0)

    # Check gradient existence, shapes and finiteness
    for x in (Q, K, V):
        assert x.grad is not None
        assert x.grad.shape == x.shape
        assert torch.isfinite(x.grad).all()

    # Case 2: B=T=d=h=1
    Q1 = torch.tensor([[[0]]], dtype=torch.float64)
    K1 = torch.tensor([[[1]]], dtype=torch.float64)
    V1 = torch.tensor([[[-2]]], dtype=torch.float64)

    A1 = torch.tensor([[[1]]], dtype=torch.float64)
    Y1 = torch.tensor([[[-2]]], dtype=torch.float64)

    # smallest-batch tests
    A, Y = nt.causal_attention(Q1, K1, V1)
    torch.testing.assert_close(A, A1)
    torch.testing.assert_close(Y, Y1)

    # Invalid dtype: float32 Q
    Q_invalid = Q0.float()

    # Invalid shape: remove the last time step of K
    K_invalid = K0[:, :-1, :].clone()

    # Invalid value: NaN in V
    V_invalid = V0.clone()
    V_invalid[0, 0, 0] = float("nan")

    # Check ValueError independently
    for name, q, k, v in (
        ("float32 Q", Q_invalid, K0, V0),
        ("shortened K", Q0, K_invalid, V0),
        ("NaN in V", Q0, K0, V_invalid),
    ):
        try:
            nt.causal_attention(q, k, v)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Expected ValueError for {name}")

    # Check expected last-row value too
    V_new = V0.clone()
    V_new[0, 2, 0] = -2

    A, Y = nt.causal_attention(Q0, K0, V0)
    A_new, Y_new = nt.causal_attention(Q0, K0, V_new)

    delta_Y = Y - Y_new
    assert delta_Y[0, 0, 0] == 0.0 # No change in first row of Y
    assert delta_Y[0, 2, 0] == 0.5 # Expected difference in last row of Y
    assert Y_new[0, 2, 0] == 0.5 # Expected new value in last row of Y
    print("All causal attention tests passed.")

# ------------------------------------------------------------------
# Runner
# ------------------------------------------------------------------

SECTIONS = [
    ("shift_tokens", test_shift_tokens),
    ("position_nll and C2 regression", test_position_nll),
    ("loss_grad", test_loss_grad),
    ("choose_fit", test_choose_fit),
    ("November 23 experiment", test_experiment),
    ("tanh_loss_grad (P5)", test_tanh_loss_grad),
    ("torch_tanh_loss_grad: fixed batch and repeat call", test_torch_tanh_fixed_batch),
    ("torch_tanh_loss_grad: smallest batch", test_torch_tanh_smallest_batch),
    ("torch_tanh_loss_grad: invalid inputs", test_torch_tanh_invalid_inputs),
    ("embed_input", test_embed_inputs),
    ("embedding_grad", test_embedding_grad),
    ("causal_attention", test_causal_attention)
]


def main():
    print(f"NumPy {np.__version__}")
    failed = []
    for name, section in SECTIONS:
        print(f"\n---------- {name} ----------")
        try:
            section()
        except Exception:
            # Report the failure and keep going, so one failure does not hide the others.
            traceback.print_exc(file=sys.stdout)
            failed.append(name)
            print(f"FAIL: {name}")
        else:
            print(f"PASS: {name}")

    print("\n========== Summary ==========")
    print(f"{len(SECTIONS) - len(failed)} of {len(SECTIONS)} sections passed.")
    if failed:
        print("Failed: " + ", ".join(failed))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
