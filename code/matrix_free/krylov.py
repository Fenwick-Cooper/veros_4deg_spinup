"""
Restarted GMRES, right preconditioned, on flat numpy vectors.

Right preconditioning: GMRES builds its Krylov space for A M^-1 and returns x = M^-1 y, so the
residual it minimises, ||b - A x||, is the true residual of A x = b (in whatever row scaling
the caller applies), whatever the preconditioner.
"""

import numpy as np


def gmres(apply_A, b, apply_Minv=None, rtol=1e-3, restart=100, max_iter=300, log=None):
    """
    Solve A x = b to a relative residual ||b - A x|| / ||b|| < rtol, from x = 0, with at most
    max_iter products by A, restarting every `restart` iterations.
    Returns (x, relative residual, iterations, history of relative residuals).
    """
    Minv = apply_Minv if apply_Minv is not None else (lambda r: r)
    b = np.asarray(b, dtype=float)
    beta0 = np.linalg.norm(b)
    x = np.zeros_like(b)
    history = [1.0]
    if beta0 == 0.0:
        return x, 0.0, 0, history
    r, total = b.copy(), 0
    while True:
        beta = np.linalg.norm(r)
        m = min(restart, max_iter - total)
        V = [r / beta]
        Z = []
        H = np.zeros((m + 1, m))
        cs, sn = np.zeros(m), np.zeros(m)
        g = np.zeros(m + 1)
        g[0] = beta
        k = 0
        for j in range(m):
            z = Minv(V[j])
            Z.append(z)
            w = apply_A(z)
            for _ in range(2):  # modified Gram-Schmidt, twice
                for i in range(j + 1):
                    c = V[i] @ w
                    H[i, j] += c
                    w = w - c * V[i]
            H[j + 1, j] = np.linalg.norm(w)
            for i in range(j):  # Givens rotations
                H[i, j], H[i + 1, j] = cs[i] * H[i, j] + sn[i] * H[i + 1, j], -sn[i] * H[i, j] + cs[i] * H[i + 1, j]
            d = np.hypot(H[j, j], H[j + 1, j])
            cs[j], sn[j] = (1.0, 0.0) if d == 0 else (H[j, j] / d, H[j + 1, j] / d)
            H[j, j], H[j + 1, j] = d, 0.0
            g[j], g[j + 1] = cs[j] * g[j], -sn[j] * g[j]
            k = j + 1
            total += 1
            rel = abs(g[j + 1]) / beta0
            history.append(rel)
            if log:
                log(f"      GMRES {total:4d}: relative residual {rel:.3e}")
            if rel < rtol or total >= max_iter or (H[j, j] == 0):
                break
            V.append(w / np.linalg.norm(w) if np.linalg.norm(w) > 0 else w)
        y = np.linalg.solve(np.triu(H[:k, :k]), g[:k]) if k else np.zeros(0)
        x = x + sum(y[i] * Z[i] for i in range(k))
        if rel < rtol or total >= max_iter:
            return x, rel, total, history
        r = b - apply_A(x)  # restart from the true residual
        total += 1


def bicgstab(apply_A, b, apply_Minv=None, rtol=1e-3, max_iter=300, log=None):
    """
    Right-preconditioned Bi-CGSTAB (van der Vorst 1992), from x = 0. Short recurrences: about
    nine vectors of storage whatever the iteration count (GMRES keeps two per iteration).
    Each iteration uses two products by A and two applications of M^-1; max_iter counts
    products by A (as for gmres), so the budgets compare. The relative residual is the
    recursively updated one; the true residual is checked at the end and returned.
    Returns (x, relative residual, products by A, history per product by A).
    """
    Minv = apply_Minv if apply_Minv is not None else (lambda r: r)
    b = np.asarray(b, dtype=float)
    beta0 = np.linalg.norm(b)
    x = np.zeros_like(b)
    history = [1.0]
    if beta0 == 0.0:
        return x, 0.0, 0, history
    r = b.copy()
    rhat = r.copy()
    rho = alpha = omega = 1.0
    v = np.zeros_like(b)
    p = np.zeros_like(b)
    total = 0
    rel = 1.0
    while total + 2 <= max_iter:
        rho_new = rhat @ r
        if rho_new == 0.0 or omega == 0.0:
            break  # breakdown
        beta = (rho_new / rho) * (alpha / omega)
        p = r + beta * (p - omega * v)
        phat = Minv(p)
        v = apply_A(phat)
        total += 1
        alpha = rho_new / (rhat @ v)
        s = r - alpha * v
        rel = np.linalg.norm(s) / beta0
        history.append(rel)
        if rel < rtol:
            x = x + alpha * phat
            break
        shat = Minv(s)
        t = apply_A(shat)
        total += 1
        omega = (t @ s) / (t @ t)
        x = x + alpha * phat + omega * shat
        r = s - omega * t
        rho = rho_new
        rel = np.linalg.norm(r) / beta0
        history.append(rel)
        if log:
            log(f"      BiCGSTAB {total:4d}: relative residual {rel:.3e}")
        if rel < rtol:
            break
    true_rel = np.linalg.norm(b - apply_A(x)) / beta0
    return x, true_rel, total, history


def _right(apply_A, apply_Minv):
    """B = A M^-1 (right preconditioning): solve B y = b, then x = M^-1 y; the residual of
    B y = b is the true residual b - A x."""
    if apply_Minv is None:
        return apply_A, (lambda y: y)
    return (lambda y: apply_A(apply_Minv(y))), apply_Minv


def idrs(apply_A, b, apply_Minv=None, s=4, rtol=1e-3, max_iter=300, log=None, seed=0, kappa=0.7):
    """
    IDR(s) with biorthogonalisation (van Gijzen and Sonneveld 2011, ACM TOMS Algorithm 913),
    right preconditioned, from x = 0. Storage about 3s + 5 vectors, fixed. IDR(1) is
    mathematically Bi-CGSTAB. max_iter counts products by A. omega uses the
    "maintaining the convergence" choice with kappa (Sleijpen and van der Vorst 1995).
    Returns (x, relative residual (true), products by A, history per product by A).
    """
    B, Minv = _right(apply_A, apply_Minv)
    b = np.asarray(b, dtype=float)
    n, beta0 = b.size, np.linalg.norm(b)
    history = [1.0]
    if beta0 == 0.0:
        return np.zeros_like(b), 0.0, 0, history
    P = np.linalg.qr(np.random.default_rng(seed).standard_normal((n, s)))[0]
    y, r = np.zeros_like(b), b.copy()
    G, U, M = np.zeros((n, s)), np.zeros((n, s)), np.eye(s)
    om, total, rel = 1.0, 0, 1.0
    while rel >= rtol and total < max_iter:
        f = P.T @ r
        for k in range(s):
            c = np.linalg.solve(np.tril(M[k:, k:]), f[k:])
            v = r - G[:, k:] @ c
            U[:, k] = U[:, k:] @ c + om * v
            G[:, k] = B(U[:, k])
            total += 1
            for i in range(k):
                a = (P[:, i] @ G[:, k]) / M[i, i]
                G[:, k] -= a * G[:, i]
                U[:, k] -= a * U[:, i]
            M[k:, k] = P[:, k:].T @ G[:, k]
            if M[k, k] == 0.0:
                break  # breakdown
            beta = f[k] / M[k, k]
            r -= beta * G[:, k]
            y += beta * U[:, k]
            rel = np.linalg.norm(r) / beta0
            history.append(rel)
            if rel < rtol or total >= max_iter:
                break
            if k + 1 < s:
                f[k + 1 :] -= beta * M[k + 1 :, k]
        if rel < rtol or total >= max_iter:
            break
        v = r.copy()  # dimension-reduction step
        t = B(v)
        total += 1
        nt, nr, ts = np.linalg.norm(t), np.linalg.norm(r), t @ r
        om = ts / nt**2
        rho = abs(ts / (nt * nr))
        if rho < kappa:
            om *= kappa / rho
        if om == 0.0:
            break
        y += om * v
        r -= om * t
        rel = np.linalg.norm(r) / beta0
        history.append(rel)
        if log:
            log(f"      IDR({s}) {total:4d}: relative residual {rel:.3e}")
    x = Minv(y)
    return x, np.linalg.norm(b - apply_A(x)) / beta0, total, history


def bicgstab_l(apply_A, b, apply_Minv=None, ell=2, rtol=1e-3, max_iter=300, log=None):
    """
    Bi-CGSTAB(ell) (Sleijpen and Fokkema 1993), right preconditioned, from x = 0: ell Bi-CG
    steps, then a minimal-residual polynomial of degree ell (complex roots possible for
    ell >= 2). Storage about 2 ell + 5 vectors, fixed. max_iter counts products by A (2 ell
    per cycle). Returns (x, relative residual (true), products by A, history per cycle).
    """
    B, Minv = _right(apply_A, apply_Minv)
    b = np.asarray(b, dtype=float)
    beta0 = np.linalg.norm(b)
    history = [1.0]
    if beta0 == 0.0:
        return np.zeros_like(b), 0.0, 0, history
    L = ell
    y = np.zeros_like(b)
    rs = [b.copy()] + [None] * L
    us = [np.zeros_like(b)] + [None] * L
    rhat = b.copy()
    rho0, alpha, omega = 1.0, 0.0, 1.0
    total, rel = 0, 1.0
    while rel >= rtol and total + 2 * L <= max_iter:
        rho0 = -omega * rho0
        for j in range(L):  # Bi-CG part
            rho1 = rhat @ rs[j]
            if rho0 == 0.0:
                return Minv(y), np.linalg.norm(b - apply_A(Minv(y))) / beta0, total, history  # breakdown
            beta = alpha * rho1 / rho0
            rho0 = rho1
            for i in range(j + 1):
                us[i] = rs[i] - beta * us[i]
            us[j + 1] = B(us[j])
            total += 1
            alpha = rho0 / (us[j + 1] @ rhat)
            for i in range(j + 1):
                rs[i] = rs[i] - alpha * us[i + 1]
            rs[j + 1] = B(rs[j])
            total += 1
            y = y + alpha * us[0]
        # minimal-residual part (modified Gram-Schmidt)
        tau = np.zeros((L + 1, L + 1))
        sigma, gp, g, gpp = np.zeros(L + 1), np.zeros(L + 1), np.zeros(L + 1), np.zeros(L + 1)
        for j in range(1, L + 1):
            for i in range(1, j):
                tau[i, j] = (rs[j] @ rs[i]) / sigma[i]
                rs[j] = rs[j] - tau[i, j] * rs[i]
            sigma[j] = rs[j] @ rs[j]
            gp[j] = (rs[0] @ rs[j]) / sigma[j]
        g[L] = gp[L]
        omega = g[L]
        for j in range(L - 1, 0, -1):
            g[j] = gp[j] - sum(tau[j, i] * g[i] for i in range(j + 1, L + 1))
        for j in range(1, L):
            gpp[j] = g[j + 1] + sum(tau[j, i] * g[i + 1] for i in range(j + 1, L))
        y = y + g[1] * rs[0]
        rs[0] = rs[0] - gp[L] * rs[L]
        us[0] = us[0] - g[L] * us[L]
        for j in range(1, L):
            us[0] = us[0] - g[j] * us[j]
            y = y + gpp[j] * rs[j]
            rs[0] = rs[0] - gp[j] * rs[j]
        rel = np.linalg.norm(rs[0]) / beta0
        history.append(rel)
        if log:
            log(f"      BiCGSTAB({L}) {total:4d}: relative residual {rel:.3e}")
    x = Minv(y)
    return x, np.linalg.norm(b - apply_A(x)) / beta0, total, history
