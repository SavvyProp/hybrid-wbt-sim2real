import jax.numpy as jnp


def schur_solve(qp_q, qp_c, cons_lhs, cons_rhs, reg: float = 1e-6):
    """Solve equality-constrained QP KKT system via Schur complement.

    Solves for x in:
        [Q  A^T] [x] = [c]
        [A   0 ] [λ]   [b]

    Args:
        qp_q:     (..., F, F)
        qp_c:     (..., F)
        cons_lhs: (..., M, F)  (A)
        cons_rhs: (..., M)     (b)
        reg: Optional Tikhonov regularization on Q (adds reg*I).

    Returns:
        x: (..., F)
    """
    squeeze_out = False
    if qp_q.ndim == 2:
        qp_q = qp_q[None, ...]
        qp_c = qp_c[None, ...]
        cons_lhs = cons_lhs[None, ...]
        cons_rhs = cons_rhs[None, ...]
        squeeze_out = True

    # Symmetrize Q
    Q = 0.5 * (qp_q + jnp.swapaxes(qp_q, -1, -2))

    F = Q.shape[-1]
    batch_shape = Q.shape[:-2]

    if reg and reg > 0.0:
        I = jnp.broadcast_to(jnp.eye(F, dtype=Q.dtype), (*batch_shape, F, F))
        Q = Q + reg * I

    A = cons_lhs
    AT = jnp.swapaxes(A, -1, -2)
    c = qp_c
    b = cons_rhs

    # Solve Q X = B for multiple RHS using jnp.linalg.solve (batched).
    def solve_Q(B):
        return jnp.linalg.solve(Q, B)

    # Q^{-1} A^T and Q^{-1} c
    Qinv_AT = solve_Q(AT)  # (..., F, M)
    Qinv_c = solve_Q(c[..., None])[..., 0]  # (..., F)

    # Schur system: S λ = A Q^{-1} c - b, where S = A Q^{-1} A^T
    S = A @ Qinv_AT  # (..., M, M)
    rhs_lam = (A @ Qinv_c[..., None])[..., 0] - b  # (..., M)

    lam = jnp.linalg.solve(S, rhs_lam[..., None])[..., 0]  # (..., M)

    # Recover x = Q^{-1}(c - A^T λ)
    x = solve_Q((c - (AT @ lam[..., None])[..., 0])[..., None])[..., 0]  # (..., F)

    if squeeze_out:
        x = x[0]
    return x