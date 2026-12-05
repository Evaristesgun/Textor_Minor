import numpy as np
import next_token as nt

def logsumexp(a, axis=None, keepdims=False):
    a = np.asarray(a, dtype=float)
    a_max = np.max(a, axis=axis, keepdims=True)
    a_max = np.where(np.isfinite(a_max), a_max, 0.0)
    with np.errstate(divide="ignore"):
        out = np.log(np.sum(np.exp(a - a_max), axis=axis, keepdims=True))
    out += a_max
    if not keepdims:
        out = np.squeeze(out, axis=axis)
    return out

rng = np.random.default_rng(20261123)

A = np.array([
    [0.08, 0.68, 0.24],
    [0.12, 0.16, 0.72],
    [0.67, 0.25, 0.08]
], dtype=np.float64)


def generate_sequences(B, seed):
    rng = np.random.default_rng(seed)
    S = np.zeros((B, 5), dtype=np.int64)
    S[:, 0] = rng.integers(0, 3, size=B)
    for i in range(B):
        for t in range(1, 5):
            S[i, t] = rng.choice(3, p=A[S[i, t-1]])
    return S

S_train = generate_sequences(20, 20261124)
S_val = generate_sequences(10, 20261125)
S_test = generate_sequences(16, 20261126)

def prepare_data(S):
    S1, S2 = S[:, :-1], S[:, 1:]
    X = np.eye(3, dtype=np.float64)[S1].reshape(-1, 3)
    y = S2.reshape(-1)
    return X, y

X_train, y_train = prepare_data(S_train)
X_val, y_val = prepare_data(S_val)
X_test, y_test = prepare_data(S_test)

if __name__ == "__main__":
    
    #----------- Test position_null() ---------------
    
    X = np.array([[0, 2, 1, 0]])
    
    M = np.array([
        [1, 1, 2],
        [1, 2, 1],
        [1, 2, 3]
    ], dtype=float)
    
    logM = np.log(M)
    
    W = np.array([
        [logM[0], logM[2], logM[1]]
    ])
    
    X1, X2 = shift_tokens(X)
    
    print(np.array_equal(X1, [[0, 2, 1]]))
    print(np.array_equal(X2, [[2, 1, 0]]))
    
    expected = np.log(24) / 3
    
    print(np.isclose(nt.position_nll(X2, W), expected))

    # ----------- Test log_grad() -------------

    X, y = X_train, y_train
    W = rng.normal(0, 0.1, size=(3, 3))
    b = np.zeros(3, dtype=np.float64)
    lam = 0.07
    h = 1e-6
    
    J, dWJ, dbJ = loss_grad(X, y, W, b, lam)
    
    dWJ_num = np.zeros_like(W)
    dbJ_num = np.zeros_like(b)
    
    # Numerical gradient with respect to W
    for i in range(W.shape[0]):
        for k in range(W.shape[1]):
            W_plus = W.copy()
            W_minus = W.copy()
            W_plus[i, k] += h
            W_minus[i, k] -= h
            J_plus = loss_grad(X, y, W_plus, b, lam)[0]
            J_minus = loss_grad(X, y, W_minus, b, lam)[0]
            dWJ_num[i, k] = (J_plus - J_minus) / (2 * h)
    
    # Numerical gradient with respect to b
    for k in range(len(b)):
        b_plus = b.copy()
        b_minus = b.copy()
        b_plus[k] += h
        b_minus[k] -= h
        J_plus = loss_grad(X, y, W, b_plus, lam)[0]
        J_minus = loss_grad(X, y, W, b_minus, lam)[0]
        dbJ_num[k] = (J_plus - J_minus) / (2 * h)
    
    # Normalized gradient errors
    err_W = np.abs(dWJ - dWJ_num) / np.maximum(
        1, np.maximum(np.abs(dWJ), np.abs(dWJ_num))
    )
    
    err_b = np.abs(dbJ - dbJ_num) / np.maximum(
        1, np.maximum(np.abs(dbJ), np.abs(dbJ_num))
    )
    
    print(np.max(err_W)) 
    print(np.max(err_b))

    #------------ Test ---------------
    # Implement `choose_fit(fits, validation)`. A penalty key indexes a returned $(W,\boldsymbol b)$ pair and its validation NLL. Minimize validation NLL, choosing the larger penalty on an exact tie. Return the key and that fitted pair. Each candidate starts at zero and takes 100 full-batch steps of size $.5$. Compare $\lambda\in\{0,.1\}$. Split seeds are 20261124, 20261125 and 20261126 respectively.

    fits = []
    val = []
    
    d = X_train.shape[1]
    K = A.shape[0]
    
    print("Lambda    Train NLL    Validation NLL")
    
    for lam in [0.0, 0.1]:
        W = np.zeros((d, K))
        b = np.zeros(K)
        fit = full_gradD(X_train, y_train, W, b, lam)
        _, (Wf, bf) = fit
        
        Z_train = Wf[S_train[:, :-1]] + bf # We include the information of the initial mapping Z_{ijk} = A_{S_{1,ij},k} here
        Z_val = Wf[S_val[:, :-1]] + bf
        train_nll = position_nll(S_train[:, 1:], Z_train)
        val_nll = position_nll(S_val[:, 1:], Z_val)
    
        fits.append(fit)
        val.append(val_nll)
    
        print(f"{lam:<9.1f} {train_nll:<12.8f} {val_nll:.8f}")
    
        assert np.isfinite(val_nll)
        assert Wf.shape == (d, K)
        assert bf.shape == (K,)
    
        np.testing.assert_allclose(
            Wf.mean(axis=1), 0, atol=1e-12
        )
        np.testing.assert_allclose(
            bf.mean(), 0, atol=1e-12
        )
    
    # Model selection
    lam_best, (W_best, b_best) = choose_fit(fits, val)
    # Test set evaluation
    Z_test = W_best[S_test[:, :-1]] + b_best
    test_nll = position_nll(S_test[:, 1:], Z_test)
    
    test_error = np.mean(
        np.argmax(X_test @ W_best + b_best, axis=1) != y_test
    )
    print(f"\nSelected lambda = {lam_best}")
    print(f"Test NLL = {test_nll:.8f}")
    print(f"Test error = {test_error:.8f}")
    
    # Verify model selection and exact tie
    assert val[[fit[0] for fit in fits].index(lam_best)] == min(val)
    assert choose_fit(fits, [1.0, 1.0])[0] == 0.1
    assert choose_fit(fits[::-1], [1.0, 1.0])[0] == 0.1

    #--------------- Test tanh neuro-network -------------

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
    
        Z, J, dU, da, dW, db = tanh_loss_grad(X, y, U, a, W, b)
    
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
    
                J_plus = tanh_loss_grad(X, y, *plus)[1]
                J_minus = tanh_loss_grad(X, y, *minus)[1]
    
                numerical[idx] = (J_plus - J_minus) / (2 * h)
    
            denominator = np.maximum(
                1.0,
                np.maximum(np.abs(grad), np.abs(numerical))
            )
    
            error = np.abs(grad - numerical) / denominator
            max_error = np.max(error)
    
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
            tanh_loss_grad(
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
                tanh_loss_grad(*args)
            except ValueError:
                print(f"{name}: passed.")
            else:
                raise AssertionError(
                    f"{name}: expected ValueError"
                )
    
        print("\nAll tests passed.")

    test_tanh_loss_grad()

    #------------- Test when activation value = 800 --------------
    
    X = np.array([[1.]], dtype=np.float64)
    U = np.array([[800.]], dtype=np.float64)
    a = np.array([0.], dtype=np.float64)
    W = np.array([[1., -1.]], dtype=np.float64)
    b = np.array([0., 0.], dtype=np.float64)
    y = np.array([1], dtype=np.int64)
    Z, J, DUJ, DaJ, DWJ, DbJ = tanh_loss_grad(X, y, U, a, W, b)
    print("Z = ", Z, '\n', "J = ", J, '\n', "grad_U = ", DUJ, '\n', "grad_a = ", DaJ, '\n', "grad_W = ", DWJ, '\n', "grad_b = ", DbJ)
    print(np.linalg.norm(Z - np.array([1, -1])) <= 1e-12, np.linalg.norm(DUJ) <= 1e-12, np.linalg.norm(DaJ) <= 1e-12)