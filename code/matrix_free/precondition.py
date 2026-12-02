"""
Preconditioners for the pseudo-time step (P/dtau - J) dx = F of march.py.

A preconditioner is an approximate inverse M^-1 of A = P/dtau - J that is cheap to apply.
GMRES then solves A M^-1 y = F, whose spread of time scales is much narrower than that of A.
Each piece below acts on some of the unknowns; Block combines them.

TracerColumns: in every water column, the fast vertical processes of the tracer equations
are solved exactly:

    A_col = I/dtau - J_col, with J_col the vertical part of J in that column: vertical
    diffusion with kappaH (plus the convective switch) and K_33, and the surface flux's
    dependence on the top-level T and S (restoring), and (`horizontal`, default) the part of
    advection and isoneutral diffusion that stays in the column, X: vertical advection
    (upwind) and the cell's own coefficient of the horizontal terms (advective outflow
    through its side faces, and the diagonal of the K_11, K_22 diffusion). For the "veros"
    form, J_col is that of Veros's own split step,
        J_col = [ (I - dt D_H)^-1 ((I - dt D_33)^-1 (I + dt X) + dt S) - I ] / dt,
    and for the "unsplit" form J_col = D_H + D_33 + S + X (D_H, D_33: vertical diffusion with
    kappaH and K_33; S: surface-flux derivative on the top level). The coupling to other
    columns is left to GMRES.
    Without X, a column whose mean nothing in the column restores (no surface restoring,
    e.g. under sea ice) has J_col singular for its mean, and the column solve multiplies that
    mean by dtau: at long dtau this gives the preconditioned operator eigenvalues of order
    dtau times the horizontal exchange rate (up to ~600 at 100 years), which GMRES cannot
    handle. With X the mean relaxes at the horizontal exchange rate. Each column's matrix is formed and inverted
    (nz x nz, all columns at once): fine at 4 degrees; at 1 degree a banded solve would be
    used instead.

Momentum: the momentum rows of A are the steady balance (no 1/dtau),

    [ -J_uu   G ] [du ]   [r_u, r_v]      J_uu: Coriolis, friction (u, v -> u, v)
    [  Dv     0 ] [dps] = [r_ps    ]      G: surface-pressure gradient (ps -> faces)
                                          Dv: depth-integrated divergence (faces -> ps)

(G and Dv are exact: Dv = sum_k dzt div, the minus of Veros's surface w). J_uu is replaced
by an approximation C that can be inverted column by column:
    - the east face u(i, j) and the north face v(i, j) of each T cell are treated as one
      pair, at every level, coupled by Coriolis with f at their common corner (Veros averages
      f v over the four v faces around a u face; this replaces the average by the paired
      face, a shift of half a cell);
    - vertical friction exactly as Veros's implicit_vert_friction applies it,
      Z = ((I - dt_mom B)^-1 - I) / dt_mom, with kappaM averaged to the face;
    - horizontal friction by its diagonal only (-A_h cos^p (2/(cos dx)^2 + 2/dy^2));
    - where a face has no wet partner at some level, |f| is added to its damping (it then
      responds like a rotating fluid rather than only through friction).
Multiplying each column's equations by dt_mom (I - dt_mom B) turns the system into a
block-tridiagonal one (2 x 2 blocks, one per level), solved by block Thomas elimination.
The surface pressure then follows from the 2-D equation S dps = r_ps + Dv C^-1 r_m with
S = Dv C^-1 G: a 9-point stencil (C^-1 couples only the paired faces), assembled by probing
with 9 coloured vectors and factorised by sparse LU (one pressure value per basin is
pinned, because ps is defined up to a constant). Then du = C^-1 (G dps - r_m). This is the
exact inverse of the momentum block with J_uu replaced by C. S is 2-D, so this also works at
1 degree (~60 000 unknowns).
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as spla


def vertical_diffusion_matrices(kappa, mask, dzt, dzw):
    """(ncol, nz, nz) matrices of matrix_free.residual.vertical_diffusion, one per column:
    kappa, mask (ncol, nz), kappa on the w level above each cell."""
    ncol, nz = kappa.shape
    D = np.zeros((ncol, nz, nz))
    mm = mask[:, :-1] & mask[:, 1:]
    a = np.where(mm, kappa[:, :-1] / dzw[:-1], 0.0)  # flux coefficient between k and k+1
    k = np.arange(nz - 1)
    D[:, k, k] -= a / dzt[:-1]
    D[:, k, k + 1] += a / dzt[:-1]
    D[:, k + 1, k + 1] -= a / dzt[1:]
    D[:, k + 1, k] += a / dzt[1:]
    return D


def column_transport_matrices(problem, x, c, wet):
    """(ncol, nz, nz) matrices X of the advection and isoneutral terms kept in a column (see
    module docstring), for the columns `wet` (flat index over nx * ny)."""
    vs = problem.vs
    mT, mu, mv = problem.mask["temp"], problem.mask["u"], problem.mask["v"]
    nx, ny, nz = mT.shape
    cyclic = bool(problem.settings.enable_cyclic_x)
    cost = np.asarray(vs.cost)[2:-2][None, :, None]
    cosu = np.asarray(vs.cosu)[2:-2]
    cosu_s = np.concatenate([[0.0], cosu[:-1]])[None, :, None]
    cosu = cosu[None, :, None]
    dxt, dxu = np.asarray(vs.dxt)[2:-2][:, None, None], np.asarray(vs.dxu)[2:-2]
    dxu_w = (np.roll(dxu, 1) if cyclic else np.concatenate([dxu[:1], dxu[:-1]]))[:, None, None]
    dxu = dxu[:, None, None]
    dyt, dyu = np.asarray(vs.dyt)[2:-2][None, :, None], np.asarray(vs.dyu)[2:-2]
    dyu_s = np.concatenate([dyu[:1], dyu[:-1]])[None, :, None]
    dyu = dyu[None, :, None]
    dzt = np.asarray(problem.dzt)

    def west(a):
        return np.roll(a, 1, axis=0) if cyclic else np.concatenate([np.zeros_like(a[:1]), a[:-1]], axis=0)

    def south(a):
        return np.concatenate([np.zeros_like(a[:, :1]), a[:, :-1]], axis=1)

    u = np.asarray(x["u"]) * mu
    v = np.asarray(x["v"]) * mv
    out = (np.maximum(u, 0) - np.minimum(west(u), 0)) / (cost * dxt) + (
        cosu * np.maximum(v, 0) - cosu_s * np.minimum(south(v), 0)
    ) / (cost * dyt)
    K11 = np.asarray(c["K_11"]) * mu
    K22 = np.asarray(c["K_22"]) * mv
    iso = (K11 / (cost * dxu) + west(K11) / (cost * dxu_w)) / (cost * dxt) + (
        cosu * K22 / dyu + cosu_s * south(K22) / dyu_s
    ) / (cost * dyt)
    dh = ((out + iso) * mT).reshape(nx * ny, nz)[wet]
    w = (np.asarray(c["w"]) * mT).reshape(nx * ny, nz)[wet]
    w[:, -1] = 0.0  # rigid lid
    wb = np.concatenate([np.zeros_like(w[:, :1]), w[:, :-1]], axis=1)  # w at the bottom of each cell
    X = np.zeros((len(dh), nz, nz))
    k = np.arange(nz)
    X[:, k, k] = -(np.maximum(w, 0) - np.minimum(wb, 0)) / dzt - dh
    X[:, k[:-1], k[1:]] = -np.minimum(w[:, :-1], 0) / dzt[:-1]
    X[:, k[1:], k[:-1]] = np.maximum(w[:, :-1], 0) / dzt[1:]
    m = mT.reshape(nx * ny, nz)[wet]
    return X * m[:, :, None] * m[:, None, :]


class TracerColumns:
    """Exact column solves of the vertical tracer processes (see module docstring).
    Acts on the tracer fields (temp, salt) among the problem's unknowns."""

    horizontal = True  # include X (module docstring)

    def __init__(self, problem, x, dtau, coefficients=None):
        self.problem, self.dtau = problem, dtau
        c = {k: np.asarray(v) for k, v in (coefficients or problem.coefficients(x)).items()}
        m = problem.mask["temp"]
        nx, ny, nz = m.shape
        self.wet = m.reshape(nx * ny, nz).any(axis=1)  # columns with water
        mask = m.reshape(nx * ny, nz)[self.wet]
        dzt, dzw = np.asarray(problem.dzt), np.asarray(problem.dzw)
        kH = c["kappaH"].reshape(nx * ny, nz)[self.wet]
        k33 = c["K_33"].reshape(nx * ny, nz)[self.wet]
        DH = vertical_diffusion_matrices(kH, mask, dzt, dzw)
        D33 = vertical_diffusion_matrices(k33, mask, dzt, dzw)
        dt = float(problem.settings.dt_tracer)
        eye = np.eye(nz)[None]
        X = column_transport_matrices(problem, x, c, self.wet) if self.horizontal else np.zeros_like(DH)
        self.Minv = {}
        for name, dQ in (("temp", c["dQT_dT"]), ("salt", c["dQS_dS"])):
            if name not in problem.unknowns:
                continue
            S = np.zeros_like(DH)
            S[:, -1, -1] = dQ.reshape(nx * ny)[self.wet] / dzt[-1] * mask[:, -1]
            if problem.form == "veros":
                J = (np.linalg.inv(eye - dt * DH) @ (np.linalg.inv(eye - dt * D33) @ (eye + dt * X) + dt * S) - eye) / dt
            else:
                J = DH + D33 + S + X
            self.Minv[name] = np.linalg.inv(eye / dtau - J)
        self.fields = tuple(self.Minv)

    def __call__(self, fields):
        """M^-1 applied to the tracer parts of a residual (dict); returns a dict of those."""
        out = {}
        nx, ny, nz = self.problem.shape
        for k in self.fields:
            z = np.zeros((nx * ny, nz))
            z[self.wet] = np.einsum("cij,cj->ci", self.Minv[k], np.asarray(fields[k]).reshape(nx * ny, nz)[self.wet])
            out[k] = z.reshape(nx, ny, nz)
        return out


# kept for count_iterations / march's "column"
ColumnPreconditioner = TracerColumns


def _inv2(M):
    """Inverse of a batch of 2 x 2 matrices (..., 2, 2)."""
    a, b, c, d = M[..., 0, 0], M[..., 0, 1], M[..., 1, 0], M[..., 1, 1]
    det = a * d - b * c
    out = np.empty_like(M)
    out[..., 0, 0], out[..., 0, 1], out[..., 1, 0], out[..., 1, 1] = d / det, -b / det, -c / det, a / det
    return out


class MomentumBlock:
    """Approximate inverse of the momentum block (see module docstring). Acts on u, v, ps."""

    fields = ("u", "v", "ps")
    h_scale = 1.0  # weight of the horizontal-friction diagonal (experiments)

    def __init__(self, problem, x, coefficients=None):
        self.problem = problem
        vs, s = problem.vs, problem.settings
        c = coefficients or problem.coefficients(x)
        kM = np.asarray(c["kappaM"])
        mu, mv, mp = problem.mask["u"], problem.mask["v"], problem.mask["ps"]
        self.mu, self.mv, self.mp = mu, mv, mp
        nx, ny, nz = mu.shape
        self.cyclic = bool(s.enable_cyclic_x)
        dt = float(s.dt_mom)
        dzt, dzw = np.asarray(vs.dzt), np.asarray(vs.dzw)
        self.dzt = dzt
        cost = np.asarray(vs.cost)[2:-2]
        cosu = np.asarray(vs.cosu)[2:-2]
        dxt, dxu = np.asarray(vs.dxt)[2:-2], np.asarray(vs.dxu)[2:-2]
        dyt, dyu = np.asarray(vs.dyt)[2:-2], np.asarray(vs.dyu)[2:-2]
        self.geom = dict(cost=cost, cosu=cosu, dxt=dxt, dxu=dxu, dyt=dyt, dyu=dyu)
        f_t = np.asarray(vs.coriolis_t)[2:-2, 2:-2]
        f_next = np.concatenate([f_t[:, 1:], f_t[:, -1:]], axis=1)
        f = 0.25 * (f_t + np.roll(f_t, -1, axis=0) + f_next + np.roll(f_next, -1, axis=0))  # corner (i+1/2, j+1/2)

        # vertical friction: Veros's tridiagonal (I - dt B), at u and v faces
        def tri(kface, m):
            delta = np.zeros((nx, ny, nz))
            delta[..., :-1] = dt / dzw[:-1] * kface[..., :-1] * m[..., 1:] * m[..., :-1]
            a = np.zeros_like(delta)
            b = np.ones_like(delta)
            cc = np.zeros_like(delta)
            a[..., 1:] = -delta[..., :-1] / dzt[1:]
            b[..., 1:] += delta[..., :-1] / dzt[1:]
            b += delta / dzt
            cc[...] = -delta / dzt
            return a, b, cc

        kM_next_y = np.concatenate([kM[:, 1:], kM[:, -1:]], axis=1)
        tu = tri(0.5 * (kM + np.roll(kM, -1, axis=0)), mu)
        tv = tri(0.5 * (kM + kM_next_y), mv)

        # horizontal friction (diagonal) and extra damping where a face has no partner
        h = np.zeros((ny,))
        if s.enable_hor_friction:
            p = s.hor_friction_cosPower if s.enable_hor_friction_cos_scaling else 0.0
            dx = np.mean(dxt)
            h = self.h_scale * s.A_h * cost**p * (2.0 / (cost * dx) ** 2 + 2.0 / dyt**2)
        hu = np.broadcast_to(h[None, :, None], (nx, ny, nz)) + np.where(mu & ~mv, np.abs(f)[..., None], 0.0)
        hv = np.broadcast_to(h[None, :, None], (nx, ny, nz)) + np.where(mv & ~mu, np.abs(f)[..., None], 0.0)
        self.tu, self.tv, self.dt = tu, tv, dt

        # block-tridiagonal system per column (see docstring), rows (U, V) at each level
        def blocks(t, hh, k_off):
            a, b, cc = t
            hm = np.concatenate([np.zeros_like(hh[..., :1]), hh[..., :-1]], axis=-1)  # h at k-1
            hp = np.concatenate([hh[..., 1:], np.zeros_like(hh[..., :1])], axis=-1)  # h at k+1
            own_d = (1 - b) - dt * b * hh
            own_l = -a - dt * a * hm
            own_u = -cc - dt * cc * hp
            return own_d, own_l, own_u, (a, b, cc)

        du_, lu_, uu_, (au, bu, cu) = blocks(tu, hu, 0)
        dv_, lv_, uv_, (av, bv, cv) = blocks(tv, hv, 0)
        F = f[..., None]
        D = np.zeros((nx, ny, nz, 2, 2))
        L = np.zeros_like(D)
        U = np.zeros_like(D)
        D[..., 0, 0], D[..., 0, 1], D[..., 1, 0], D[..., 1, 1] = du_, dt * F * bu, -dt * F * bv, dv_
        L[..., 0, 0], L[..., 0, 1], L[..., 1, 0], L[..., 1, 1] = lu_, dt * F * au, -dt * F * av, lv_
        U[..., 0, 0], U[..., 0, 1], U[..., 1, 0], U[..., 1, 1] = uu_, dt * F * cu, -dt * F * cv, uv_
        # land rows: identity (U or V = 0)
        for i, m in ((0, mu), (1, mv)):
            D[..., i, :] = np.where(m[..., None], D[..., i, :], 0.0)
            L[..., i, :] = np.where(m[..., None], L[..., i, :], 0.0)
            U[..., i, :] = np.where(m[..., None], U[..., i, :], 0.0)
            D[..., i, i] = np.where(m, D[..., i, i], 1.0)
        # block Thomas: factorise once
        Minv = np.zeros_like(D)
        Cp = np.zeros_like(D)
        Minv[..., 0, :, :] = _inv2(D[..., 0, :, :])
        Cp[..., 0, :, :] = Minv[..., 0, :, :] @ U[..., 0, :, :]
        for k in range(1, nz):
            Mk = D[..., k, :, :] - L[..., k, :, :] @ Cp[..., k - 1, :, :]
            Minv[..., k, :, :] = _inv2(Mk)
            Cp[..., k, :, :] = Minv[..., k, :, :] @ U[..., k, :, :]
        self.L, self.Minv_k, self.Cp = L, Minv, Cp

        self._build_schur()

    # ---- the pieces ----------------------------------------------------------------
    def _tmul(self, t, q):
        a, b, c = t
        out = b * q
        out[..., 1:] += a[..., 1:] * q[..., :-1]
        out[..., :-1] += c[..., :-1] * q[..., 1:]
        return out

    def solve_C(self, qu, qv):
        """(du, dv) with C (du, dv) = (qu, qv), C the column approximation of J_uu."""
        nz = qu.shape[-1]
        r = np.stack([self.dt * self._tmul(self.tu, qu) * self.mu, self.dt * self._tmul(self.tv, qv) * self.mv], axis=-1)
        y = np.zeros_like(r)
        y[..., 0, :] = np.einsum("...ij,...j->...i", self.Minv_k[..., 0, :, :], r[..., 0, :])
        for k in range(1, nz):
            rk = r[..., k, :] - np.einsum("...ij,...j->...i", self.L[..., k, :, :], y[..., k - 1, :])
            y[..., k, :] = np.einsum("...ij,...j->...i", self.Minv_k[..., k, :, :], rk)
        for k in range(nz - 2, -1, -1):
            y[..., k, :] -= np.einsum("...ij,...j->...i", self.Cp[..., k, :, :], y[..., k + 1, :])
        return y[..., 0] * self.mu, y[..., 1] * self.mv

    def grad(self, ps):
        """G ps: surface-pressure gradient on u and v faces (as residual.py subtracts it)."""
        g = self.geom
        ps = np.where(self.mp, ps, 0.0)
        e = np.roll(ps, -1, axis=0) if self.cyclic else np.concatenate([ps[1:], ps[-1:]], axis=0)
        n = np.concatenate([ps[:, 1:], ps[:, -1:]], axis=1)
        gx = (e - ps) / (g["cost"][None, :] * g["dxu"][:, None])
        gy = (n - ps) / g["dyu"][None, :]
        return gx[..., None] * self.mu, gy[..., None] * self.mv

    def div(self, u, v):
        """Dv (u, v) = sum_k dzt div: minus Veros's vertical velocity at the surface."""
        g = self.geom
        u, v = u * self.mu, v * self.mv
        uw = np.roll(u, 1, axis=0) if self.cyclic else np.concatenate([np.zeros_like(u[:1]), u[:-1]], axis=0)
        vs_ = np.concatenate([np.zeros_like(v[:, :1]), v[:, :-1]], axis=1)
        cosu_s = np.concatenate([[0.0], g["cosu"][:-1]])
        d = (u - uw) / (g["cost"][None, :, None] * g["dxt"][:, None, None]) + (
            g["cosu"][None, :, None] * v - cosu_s[None, :, None] * vs_
        ) / (g["cost"][None, :, None] * g["dyt"][None, :, None])
        mT = self.problem.mask["temp"]
        return np.where(self.mp, (d * mT * self.dzt).sum(axis=-1), 0.0)

    def _schur_apply(self, ps):
        gu, gv = self.grad(ps)
        return self.div(*self.solve_C(gu, gv))

    def _build_schur(self):
        mp = self.mp
        nx, ny = mp.shape
        idx = -np.ones((nx, ny), dtype=int)
        idx[mp] = np.arange(int(mp.sum()))
        I, J = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        rows, cols, vals = [], [], []
        for a in range(3):
            for b in range(3):
                e = (mp & (I % 3 == a) & (J % 3 == b)).astype(float)
                if not e.any():
                    continue
                s = self._schur_apply(e)
                di = (a - I + 1) % 3 - 1  # the source in this colour within one cell
                dj = (b - J + 1) % 3 - 1
                si = (I + di) % nx if self.cyclic else I + di
                sj = J + dj
                ok = mp & (s != 0) & (sj >= 0) & (sj < ny) & (si >= 0) & (si < nx)
                src = idx[np.clip(si, 0, nx - 1), np.clip(sj, 0, ny - 1)]
                ok &= src >= 0
                rows.append(idx[ok])
                cols.append(src[ok])
                vals.append(s[ok])
        n = int(mp.sum())
        S = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        self.S_unpinned = S
        # one pinned value per basin (connected component)
        ncomp, labels = csgraph.connected_components(S, directed=False)
        pins = np.array([np.flatnonzero(labels == c)[0] for c in range(ncomp)])
        S = S.tolil()
        for p in pins:
            S.rows[p], S.data[p] = [p], [1.0]
        self.pins, self.idx = pins, idx
        self.S_lu = spla.splu(S.tocsc())

    def schur_check(self, rng=None):
        """Relative difference between the assembled S and S applied directly (should be ~1e-15)."""
        rng = rng or np.random.default_rng(0)
        ps = np.where(self.mp, rng.standard_normal(self.mp.shape), 0.0)
        direct = self._schur_apply(ps)[self.mp]
        assembled = self.S_unpinned @ ps[self.mp]
        return float(np.linalg.norm(direct - assembled) / np.linalg.norm(direct))

    def __call__(self, fields):
        """Approximate inverse of the momentum rows of A = P/dtau - J (rows -J_uu, G; Dv)."""
        ru, rv, rp = (np.asarray(fields[k]) for k in ("u", "v", "ps"))
        au, av = self.solve_C(ru, rv)  # C^-1 r_m
        rhs = (np.asarray(rp) + self.div(au, av))[self.mp]
        rhs[self.pins] = 0.0
        dp = np.zeros(self.mp.shape)
        dp[self.mp] = self.S_lu.solve(rhs)
        gu, gv = self.grad(dp)
        bu, bv = self.solve_C(gu, gv)
        return {"u": (bu - au) * self.mu, "v": (bv - av) * self.mv, "ps": dp}


class Block:
    """Combines pieces into one M^-1 on all the unknowns.

    pieces   list of preconditioners, each with .fields and __call__(fields) -> dict
    identity dict field -> factor used for fields no piece covers (march.py: the identity
              in its scaled variables)
    apply_A  function(dict of fields) -> dict (the unscaled operator A); if given, the pieces
             are applied in order as block Gauss-Seidel: each later piece sees the residual
             minus A applied to the corrections already made (costs one product by A per
             extra piece). Without it, block-diagonal.
    """

    def __init__(self, pieces, identity, apply_A=None):
        self.pieces, self.identity, self.apply_A = pieces, identity, apply_A

    def __call__(self, fields):
        out = {}
        r = dict(fields)
        for n, piece in enumerate(self.pieces):
            if n > 0 and self.apply_A is not None and out:
                full = {k: out.get(k, np.zeros_like(np.asarray(v))) for k, v in fields.items()}
                Az = self.apply_A(full)
                r = {k: np.asarray(fields[k]) - (np.asarray(Az[k]) if k in piece.fields else 0.0) for k in fields}
            out.update(piece({k: r[k] for k in piece.fields}))
        for k, v in fields.items():
            if k not in out:
                out[k] = np.asarray(v) * self.identity[k]
        return out


class ExactMomentum:
    """Exact solve of the momentum rows of A (without momentum advection), by sparse LU.

    J_uu is column-dense (Veros's implicit vertical friction Z = ((I - dt B)^-1 - I)/dt), but
    multiplying each face column's rows by dt (I - dt B) (Veros's tridiagonal T) gives
        dt T J_uu = (I - T) + dt T R,
    R the rest (Coriolis, horizontal friction): sparse, reaching one cell sideways and one
    level up or down. So the momentum rows, multiplied by dt T, form the sparse system
        [ -dt T J_uu   dt T G ] [du ]   [dt T r_m]
        [  Dv          0      ] [dps] = [r_ps    ]
    dt T J_uu is assembled by probing J (3 x 3 x 3 colours per field: 54 products), with
    momentum advection left out (it couples whole columns through w); G and Dv as in
    MomentumBlock. One p_s per basin is pinned. This is the exact inverse of the momentum
    block without momentum advection; at 4 degrees it shows what a perfect momentum
    preconditioner would give. At 4 degrees with 115 levels the complete LU is too large
    (SuperLU: 29 min, 2.4e9 nonzeros, more memory than the M3 has), and an incomplete LU of
    the whole matrix breaks down (the p_s rows have a zero diagonal). So `mode` (class
    attribute) chooses:
        "ilu-schur" (default)  an incomplete LU (scipy spilu, drop_tol and fill_factor below)
                               of the u, v block only, -dt T J_uu (exact horizontal friction
                               and four-face Coriolis; its diagonal is non-zero), used in
                               MomentumBlock's block elimination in place of the column
                               approximation C, with MomentumBlock's 2-D p_s matrix S;
        "ilu-dense-schur"      the same ILU of the u, v block, but the exact Schur complement
                               of the assembled matrix, -A_pu ILU^-1 A_up (dense, one ILU solve
                               per p_s unknown; 2,317 at 4 degrees, too many at 1 degree), so the
                               block elimination is exact up to the ILU. MomentumBlock's S, built
                               from the column approximation C, is the dominant error of
                               "ilu-schur" (241 iterations on the p_s system alone at 4 degrees);
        "lu"                   the complete LU of the whole matrix (small grids only);
        "assemble"             no factorisation: the pinned matrix is kept as `A`
                               (assemble_momentum_matrix.py, for lu_factor_test.py).
    """

    fields = ("u", "v", "ps")
    mode = "ilu-schur"
    drop_tol, fill_factor = 1e-4, 10.0
    # partial pivoting and a fill-reducing ordering are needed: with the defaults (and with
    # diag_pivot_thresh 1, or the natural ordering) SuperLU reports "exactly singular",
    # because ~17,000 rows are dominated by Coriolis rather than their diagonal
    diag_pivot_thresh, permc_spec = 0.1, "MMD_AT_PLUS_A"

    def __init__(self, problem, x, coefficients=None, log=None):
        import time

        from .residual import SteadyProblem

        t0 = time.time()
        lin = getattr(problem, "_linear_momentum_problem", None)
        if lin is None:
            lin = SteadyProblem(
                problem.model, form=problem.form, closures=problem.closures, freeze=tuple(problem.freeze),
                nonlinear_momentum=False, kappa_conv=problem.kappa_conv, unknowns=("u", "v", "ps"),
            )  # fmt: skip
            problem._linear_momentum_problem = lin
        lin.convecting = problem.convecting
        mb = MomentumBlock(problem, x, coefficients)  # for T, G, Dv and the basins
        self.mb = mb
        _, Jx = lin.linearize(x)
        mu, mv, mp = mb.mu, mb.mv, mb.mp
        nx, ny, nz = mu.shape
        masks = {"u": mu, "v": mv, "ps": mp}
        idx, off = {}, 0
        for k in ("u", "v", "ps"):
            a = -np.ones(masks[k].shape, dtype=int)
            a[masks[k]] = off + np.arange(int(masks[k].sum()))
            idx[k] = a
            off += int(masks[k].sum())
        self.idx, self.n = idx, off
        dt = mb.dt

        def dtT(qu, qv):
            return dt * mb._tmul(mb.tu, qu) * mu, dt * mb._tmul(mb.tv, qv) * mv

        rows, cols, vals = [], [], []
        I, Jg, K = np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")
        n_products = 0
        for src in ("u", "v"):
            for a in range(3):
                for b in range(3):
                    for c in range(3):
                        e = (masks[src] & (I % 3 == a) & (Jg % 3 == b) & (K % 3 == c)).astype(float)
                        if not e.any():
                            continue
                        Jv = Jx({src: e})
                        n_products += 1
                        ru, rv = dtT(np.asarray(Jv["u"]), np.asarray(Jv["v"]))
                        for tgt, r in (("u", -ru), ("v", -rv), ("ps", -np.asarray(Jv["ps"]))):
                            m = masks[tgt] & (r != 0)
                            if tgt == "ps":
                                continue  # Dv is added exactly below
                            ti, tj, tk = np.nonzero(m)
                            si = (ti + (a - ti + 1) % 3 - 1) % nx
                            sj = tj + (b - tj + 1) % 3 - 1
                            sk = tk + (c - tk + 1) % 3 - 1
                            ok = (sj >= 0) & (sj < ny) & (sk >= 0) & (sk < nz)
                            s_id = -np.ones(len(ti), dtype=int)
                            s_id[ok] = idx[src][si[ok], sj[ok], sk[ok]]
                            good = s_id >= 0
                            rows.append(idx[tgt][ti, tj, tk][good])
                            cols.append(s_id[good])
                            vals.append(r[ti, tj, tk][good])
        # dt T G (ps -> u, v rows), probed with 3 x 3 colours of ps
        I2, J2 = np.meshgrid(np.arange(nx), np.arange(ny), indexing="ij")
        for a in range(3):
            for b in range(3):
                e = (mp & (I2 % 3 == a) & (J2 % 3 == b)).astype(float)
                gu, gv = mb.grad(e)
                ru, rv = dtT(gu, gv)
                for tgt, r in (("u", ru), ("v", rv)):
                    ti, tj, tk = np.nonzero(masks[tgt] & (r != 0))
                    si = (ti + (a - ti + 1) % 3 - 1) % nx
                    sj = tj + (b - tj + 1) % 3 - 1
                    ok = (sj >= 0) & (sj < ny)
                    s_id = -np.ones(len(ti), dtype=int)
                    s_id[ok] = idx["ps"][si[ok], sj[ok]]
                    good = s_id >= 0
                    rows.append(idx[tgt][ti, tj, tk][good])
                    cols.append(s_id[good])
                    vals.append(r[ti, tj, tk][good])
        # Dv (u, v -> ps rows), exactly
        g = mb.geom
        cost, dxt, dyt = g["cost"], g["dxt"], g["dyt"]
        mT = problem.mask["temp"]
        for src, terms in (
            ("u", ((0, 0, 1.0), (1, 0, -1.0))),  # (shift of the T cell east, north, sign): T cell i gets u_i, -u_(i-1)
            ("v", ((0, 0, 1.0), (0, 1, -1.0))),
        ):
            si_, sj_, sk_ = np.nonzero(masks[src])
            for di, dj, sign in terms:
                ti = (si_ + di) % nx
                tj = sj_ + dj
                ok = tj < ny
                ti, tj, si2, sj2, sk2 = ti[ok], tj[ok], si_[ok], sj_[ok], sk_[ok]
                if src == "u":
                    coef = sign / (cost[tj] * dxt[ti])
                else:
                    coef = sign * g["cosu"][sj2] / (cost[tj] * dyt[tj])
                coef = coef * mb.dzt[sk2] * mT[ti, tj, sk2]
                keep = mp[ti, tj] & (coef != 0)
                rows.append(idx["ps"][ti[keep], tj[keep]])
                cols.append(idx[src][si2[keep], sj2[keep], sk2[keep]])
                vals.append(coef[keep])
        A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(off, off))
        self.A_unpinned = A
        self.n_uv = int(mu.sum() + mv.sum())
        self.n_products, self.Jx_lin, self.dtT = n_products, Jx, dtT
        if self.mode in ("ilu-schur", "ilu-dense-schur"):
            self.build_time = time.time() - t0
            t1 = time.time()
            self.ilu_uv = spla.spilu(A[: self.n_uv, : self.n_uv].tocsc(), drop_tol=self.drop_tol, fill_factor=self.fill_factor,
                                      diag_pivot_thresh=self.diag_pivot_thresh, permc_spec=self.permc_spec)
            self.factor_time = time.time() - t1
            if self.mode == "ilu-dense-schur":
                import scipy.linalg as sla

                t2 = time.time()
                n = self.n_uv
                A = A.tocsr()
                self.A12, self.A21 = A[:n, n:].tocsc(), A[n:, :n].tocsr()
                m = A.shape[0] - n
                Sd = np.empty((m, m))
                for j0 in range(0, m, 200):
                    cols = self.A12[:, j0 : j0 + 200].toarray()
                    Sd[:, j0 : j0 + 200] = -(self.A21 @ self.ilu_uv.solve(cols)) + A[n:, n + j0 : n + j0 + 200].toarray()
                self.schur_pins = mb.pins
                Sd[mb.pins, :] = 0.0
                Sd[:, mb.pins] = 0.0
                Sd[mb.pins, mb.pins] = 1.0
                self.Sd_lu = sla.lu_factor(Sd)
                self.factor_time += time.time() - t2
                if log:
                    log(f"   exact Schur complement: {m} x {m}, dense, {time.time() - t2:.0f} s")
            if log:
                log(f"   momentum (ILU of u, v block): {self.n_uv} unknowns, {A.nnz} nonzeros, {n_products} products, "
                    f"built {self.build_time:.0f} s, ILU {self.factor_time:.0f} s, fill {self.ilu_uv.L.nnz + self.ilu_uv.U.nnz:.3g}")  # fmt: skip
            return
        self.pins = idx["ps"][mp][mb.pins]
        A = A.tolil()
        for p in self.pins:
            A.rows[p], A.data[p] = [p], [1.0]
        A = A.tocsc()
        for p in self.pins:  # (A[:, p] = 0 would store an explicit zero in every row)
            A.data[A.indptr[p] : A.indptr[p + 1]] = np.where(A.indices[A.indptr[p] : A.indptr[p + 1]] == p, 1.0, 0.0)
        A.eliminate_zeros()
        self.build_time = time.time() - t0
        if self.mode == "assemble":
            self.A = A
            return
        t1 = time.time()
        self.lu = spla.splu(A.tocsc())
        self.factor_time = time.time() - t1
        if log:
            log(f"   exact momentum: {off} unknowns, {A.nnz} nonzeros, {n_products} products, built {self.build_time:.0f} s, "
                f"LU {self.factor_time:.0f} s, fill {self.lu.L.nnz + self.lu.U.nnz:.3g}")  # fmt: skip

    def check(self, rng=None):
        """Relative difference between the assembled matrix and [-dt T J_m; -J_ps] applied to a
        random (u, v, ps) through jax (no momentum advection): ~1e-15 if the probing is right."""
        rng = rng or np.random.default_rng(0)
        mb = self.mb
        f = {k: np.where(m, rng.standard_normal(m.shape), 0.0) for k, m in (("u", mb.mu), ("v", mb.mv), ("ps", mb.mp))}
        Jv = self.Jx_lin(f)
        ru, rv = self.dtT(np.asarray(Jv["u"]), np.asarray(Jv["v"]))
        direct = np.concatenate([-ru[mb.mu], -rv[mb.mv], -np.asarray(Jv["ps"])[mb.mp]])
        vec = np.concatenate([f["u"][mb.mu], f["v"][mb.mv], f["ps"][mb.mp]])
        return float(np.linalg.norm(self.A_unpinned @ vec - direct) / np.linalg.norm(direct))

    def solve_uv(self, qu, qv):
        """(du, dv) with J_uu (du, dv) = (qu, qv), J_uu approximated by the ILU."""
        mb = self.mb
        tu, tv = self.dtT(qu, qv)
        z = -self.ilu_uv.solve(np.concatenate([tu[mb.mu], tv[mb.mv]]))
        du, dv = np.zeros(mb.mu.shape), np.zeros(mb.mv.shape)
        n_u = int(mb.mu.sum())
        du[mb.mu], dv[mb.mv] = z[:n_u], z[n_u:]
        return du, dv

    def __call__(self, fields):
        mb = self.mb
        if self.mode == "ilu-dense-schur":  # [A11 A12; A21 0] z = [dt T r_m; r_p], A11 by the ILU
            import scipy.linalg as sla

            ru, rv = self.dtT(np.asarray(fields["u"]), np.asarray(fields["v"]))
            rm = np.concatenate([ru[mb.mu], rv[mb.mv]])
            rp = np.asarray(fields["ps"])[mb.mp].copy()
            y = self.ilu_uv.solve(rm)
            rhs = rp - self.A21 @ y
            rhs[self.schur_pins] = 0.0
            zp = sla.lu_solve(self.Sd_lu, rhs)
            zm = self.ilu_uv.solve(rm - self.A12 @ zp)
            out = {k: np.zeros(m.shape) for k, m in (("u", mb.mu), ("v", mb.mv), ("ps", mb.mp))}
            n_u = int(mb.mu.sum())
            out["u"][mb.mu], out["v"][mb.mv], out["ps"][mb.mp] = zm[:n_u], zm[n_u:], zp
            return out
        if self.mode == "ilu-schur":  # MomentumBlock's elimination with the ILU for J_uu
            ru, rv, rp = (np.asarray(fields[k]) for k in ("u", "v", "ps"))
            au, av = self.solve_uv(ru, rv)
            rhs = (rp + mb.div(au, av))[mb.mp]
            rhs[mb.pins] = 0.0
            dp = np.zeros(mb.mp.shape)
            dp[mb.mp] = mb.S_lu.solve(rhs)
            bu, bv = self.solve_uv(*mb.grad(dp))
            return {"u": (bu - au) * mb.mu, "v": (bv - av) * mb.mv, "ps": dp}
        ru, rv = self.dtT(np.asarray(fields["u"]), np.asarray(fields["v"]))
        rhs = np.concatenate([ru[mb.mu], rv[mb.mv], np.asarray(fields["ps"])[mb.mp]])
        rhs[self.pins] = 0.0
        z = self.lu.solve(rhs)
        out = {k: np.zeros(m.shape) for k, m in (("u", mb.mu), ("v", mb.mv), ("ps", mb.mp))}
        n_u, n_v = int(mb.mu.sum()), int(mb.mv.sum())
        out["u"][mb.mu] = z[:n_u]
        out["v"][mb.mv] = z[n_u : n_u + n_v]
        out["ps"][mb.mp] = z[n_u + n_v :]
        return out


class RefinedMomentum:
    """A momentum preconditioner M (~(-J_mm)^-1; dict in, dict out, unscaled) improved by
    `steps` corrections of iterative refinement against the momentum rows of J:
        z = M r;  repeat: z += M (r + J_mm z).
    Why: one application of ExactMomentum ("ilu-dense-schur") leaves a momentum residual of
    3.5e-3 (grid-scale) to 8.8e-3 (large-scale) because of the ILU, i.e. a relative error of
    6e-5 to 4e-4 in the tracer rows of the slaved operator (SchurFactorisation, coarse level
    "coarseS"), while the slowest coupled modes are ~3e-6 of the operator's entries. Each
    correction divides the residual by ~30-100 (3 steps: ~1e-7). Cost per step: one product by
    J and one application of M."""

    def __init__(self, inner, problem, Jx, steps=3):
        self.inner, self.problem, self.Jx, self.steps = inner, problem, Jx, steps
        self.fields = tuple(inner.fields)
        self.mask = {k: np.asarray(problem.mask[k]) for k in problem.unknowns}

    def __call__(self, r):
        z = {k: np.asarray(v, dtype=float) for k, v in self.inner(r).items()}
        for _ in range(self.steps):
            full = {k: (np.where(self.mask[k], z[k], 0.0) if k in z else np.zeros(self.mask[k].shape)) for k in self.problem.unknowns}
            Jz = self.Jx(full)
            e = {k: np.where(self.mask[k], np.asarray(r[k]) + np.asarray(Jz[k]), 0.0) for k in self.fields}
            dz = self.inner(e)
            z = {k: z[k] + np.asarray(dz[k]) for k in z}
        return z
