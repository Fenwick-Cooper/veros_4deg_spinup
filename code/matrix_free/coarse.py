"""
The coarse level of the two-level preconditioner (march.py, precond "...+coarse").

Why. The column preconditioners (precondition.py) solve each water column exactly but
cannot move information sideways: a basin-scale adjustment needs about one GMRES iteration
per grid cell it has to cross. Pseudo-time steps longer than about a year are dominated by
such slow, large-scale modes. A coarse level represents them with few unknowns and solves
for them directly.

Coarse space (aggregation). Each coarse unknown is one field (T, S, u, v or p_s) constant over
an aggregate of fine unknowns: `block` x `block` water columns horizontally (2 x 2: 8 degrees
under the 4-degree model), and in the vertical the fine levels grouped into layers (default:
the 15 levels of Veros's 4-degree grid). P (fine x coarse) is that piecewise-constant
interpolation; P^T sums over an aggregate.

Coarse operator (Galerkin). A_c = P^T A P, with A the scaled step operator of march.py,
A(dtau) = P_tr - D(dtau) Jt, where Jt is J in march.py's scaled variables at dtau = 1 s, P_tr
the identity on tracer rows and D(dtau) = dtau on tracer rows, 1 on momentum rows. So
    A_c(dtau) = P^T P_tr P - D_c(dtau) Jt_c,     Jt_c = P^T Jt P,
and Jt_c is built once per state x; changing dtau only rescales rows. Jt_c is assembled by
probing: Jt applied to sums of coarse basis vectors far enough apart not to overlap (fine J
reaches 2 cells sideways, so 3 x 3 horizontal colours, times one per layer and field because
J couples whole columns); about 9 * (4 * layers) + 9 products by J. The constant surface
pressure of each basin is pinned (p_s is defined up to a constant).

Two-level preconditioner (multiplicative), in the scaled variables, for a residual r:
    z  = S r                        smoother: the column (+ momentum) preconditioner
    z += P A_c^-1 P^T (r - A z)     coarse correction of what the smoother left
    z += S (r - A z)                (with "post") smoother again
One or two extra products by A per GMRES iteration.

Slaved velocities ("coarseS"). In the coupled problem the momentum rows have no 1/dtau: the
velocities and p_s follow the density field instantly. A coarse level on the tracers alone
("coarseT") misses that, because the tracer operator the coupled problem actually sees is the
Schur complement
    S_T = A_TT - A_Tm A_mm^-1 A_mT = P_tr - dtau J_eff,   J_eff = Jt_TT - Jt_Tm Jt_mm^-1 Jt_mT,
tracer transport plus the transport by the flow that the tracer change itself drives. With
`momentum` (a momentum preconditioner, ~A_mm^-1), a tracer vector y is extended by its slaved
momentum y_m = -A_mm^-1 A_mT y, and the coarse level is built on
    J_eff y = (Jt (y + y_m)) restricted to the tracer rows,
probed like Jt (two products by J and one momentum solve per probe). The coarse correction
then prolongs with the same extension, P_ext c = P c + slave(P c), so it changes the tracers
and the velocities together and leaves the momentum residual alone; restriction is P^T on the
tracer rows. Because the momentum response is global (p_s), probing with a few colours aliases
distant couplings onto near ones; `colours` sets the spacing and check() measures the error.
"""

import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import scipy.sparse.linalg as spla

TRACERS = ("temp", "salt")
# interfaces (m) of the 15 levels of Veros's 4-degree grid (dz 50, 70, ..., 690)
LAYERS_4DEG = np.cumsum([50.0, 70.0, 100.0, 140.0, 190.0, 240.0, 290.0, 340.0, 390.0, 440.0, 490.0, 540.0, 590.0, 640.0])


class _DenseLU:
    def __init__(self, A):
        import scipy.linalg as sla

        self.f = sla.lu_factor(A, check_finite=False)

    def solve(self, b):
        import scipy.linalg as sla

        return sla.lu_solve(self.f, b, check_finite=False)


def factorise(A):
    """Sparse LU, or dense LU for a dense coarse matrix; either has .solve(b)."""
    return _DenseLU(A) if isinstance(A, np.ndarray) else spla.splu(A)


def make_slave(problem, Jt, momentum):
    """slave(y) = -A_mm^-1 A_mT y: the velocities and p_s that balance the tracer part of y,
    in march.py's scaled packed variables (the momentum rows do not depend on dtau). Jt: J in
    those variables at dtau = 1 s; momentum: a momentum preconditioner (~(-J_mm)^-1, dict in,
    dict out, unscaled), so slave(y) = M (Jt y)_m."""
    from .march import TRACERS as _TR
    from .march import Packer, Scaling

    pk = Packer(problem)
    sc = Scaling(problem, 1.0)
    is_tr = np.concatenate([np.full(n, k in _TR) for k, n in zip(pk.keys, pk.sizes)])
    inv_w = {k: 1.0 / v for k, v in sc.w.items()}
    inv_c = {k: 1.0 / v for k, v in sc.c.items()}
    mfields = tuple(momentum.fields)

    def slave(y):
        g = Jt(np.where(is_tr, y, 0.0))
        r = pk.unpack(np.where(is_tr, 0.0, g), inv_w)
        corr = momentum({k: r[k] for k in mfields})
        full = {k: (np.asarray(corr[k]) if k in corr else np.zeros(pk.mask[k].shape)) for k in pk.keys}
        return np.where(is_tr, 0.0, pk.pack(full, inv_c))

    return slave


class Aggregation:
    """The coarse space: maps between march.py's packed fine vectors and coarse vectors."""

    def __init__(self, problem, block=2, layer_bounds=LAYERS_4DEG, fields=None):
        """fields: the unknowns given coarse counterparts (default all); the others have
        none (their rows and columns are left out of the coarse space)."""
        self.problem, self.block = problem, block
        self.fields = tuple(k for k in problem.unknowns if fields is None or k in fields)
        vs = problem.vs
        depth = -np.asarray(vs.zt)  # cell-centre depth (m), positive
        self.layer = np.searchsorted(layer_bounds, depth)  # 0 = top layer
        self.n_layers = int(self.layer.max()) + 1
        nx, ny, nz = problem.shape
        self.NX, self.NY = -(-nx // block), -(-ny // block)
        self.cyclic = bool(problem.settings.enable_cyclic_x) and nx % block == 0
        rows, cols = [], []
        self.meta = []  # per field: (field index, I, J, L) arrays of the coarse unknowns
        self.lookup = {}
        offset_f, offset_c = 0, 0
        for fi, k in enumerate(problem.unknowns):
            m = problem.mask[k]
            if k not in self.fields:
                offset_f += int(m.sum())
                continue
            pos = np.argwhere(m)  # in the order of the packed vector (C order of the mask)
            I, J = pos[:, 0] // block, pos[:, 1] // block
            L = self.layer[pos[:, 2]] if m.ndim == 3 else np.zeros(len(pos), dtype=int)
            key = (I * self.NY + J) * self.n_layers + L
            uniq, inv = np.unique(key, return_inverse=True)
            rows.append(offset_f + np.arange(len(pos)))
            cols.append(offset_c + inv)
            cI = uniq // self.n_layers // self.NY
            cJ = uniq // self.n_layers % self.NY
            cL = uniq % self.n_layers
            lk = -np.ones((self.NX, self.NY, self.n_layers), dtype=int)
            lk[cI, cJ, cL] = offset_c + np.arange(len(uniq))
            self.lookup[k] = lk
            self.meta.append((np.full(len(uniq), fi), cI, cJ, cL))
            offset_f += len(pos)
            offset_c += len(uniq)
        self.n_fine, self.n_coarse = offset_f, offset_c
        self.lookup = {k: v for k, v in self.lookup.items()}
        r, c = np.concatenate(rows), np.concatenate(cols)
        self.P = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(self.n_fine, self.n_coarse))
        self.PT = self.P.T.tocsr()
        self.field = np.concatenate([m[0] for m in self.meta])
        self.I = np.concatenate([m[1] for m in self.meta])
        self.J = np.concatenate([m[2] for m in self.meta])
        self.L = np.concatenate([m[3] for m in self.meta])
        self.is_tracer = np.isin(self.field, [problem.unknowns.index(k) for k in TRACERS if k in problem.unknowns])
        self.size = np.asarray(self.PT.sum(axis=1)).ravel()  # fine unknowns per aggregate


class CoarseOperator:
    """Jt_c = P^T Jt P at the state x, assembled by probing (see module docstring)."""

    def __init__(self, problem, x, agg=None, Jx=None, log=None, momentum=None, colours=3, cache=None):
        """momentum: a momentum preconditioner (precondition.ExactMomentum or MomentumBlock)
        to build the coarse level on the slaved-velocity tracer operator J_eff (module
        docstring; agg must then cover only T and S). colours: horizontal colours per
        direction in the probing (odd; couplings further than colours // 2 aggregates are
        aliased onto nearer ones). colours 0 or None: exact, one probe per coarse unknown,
        stored dense (small grids only; `cache`, an .npy file, is read if it exists, otherwise
        written)."""
        from .march import TRACERS as _TR
        from .march import Packer, Scaling  # (avoid a circular import)

        t0 = time.time()
        self.problem, self.agg = problem, agg or Aggregation(problem)
        agg = self.agg
        if Jx is None:
            _, Jx = problem.linearize(x)
        pk = Packer(problem)
        sc = Scaling(problem, 1.0)

        def Jt(y):
            return pk.pack(Jx(pk.unpack(y, sc.c)), sc.w)

        self.slave = None
        if momentum is not None:
            if set(agg.fields) - set(_TR):
                raise ValueError("the slaved-velocity coarse level needs a tracer-only aggregation")
            self.slave = make_slave(problem, Jt, momentum)
            slave = self.slave
            self.op = lambda y: Jt(y + slave(y))
        else:
            self.op = Jt
        self.Jt = Jt
        op = self.op
        self.dense = not colours
        n = agg.n_coarse
        n_products = 0
        if self.dense:
            import os

            if cache is not None and os.path.exists(cache):
                self.Jt_c = np.load(cache)
            else:
                self.Jt_c = np.zeros((n, n))
                for i in range(n):
                    e = np.zeros(n)
                    e[i] = 1.0
                    self.Jt_c[:, i] = agg.PT @ op(agg.P @ e)
                    n_products += 1
                    if log and (i + 1) % 2000 == 0:
                        log(f"   exact coarse operator: {i + 1} / {n} probes, {time.time() - t0:.0f} s")
                if cache is not None:
                    np.save(cache, self.Jt_c)
        nc, h = (colours or 1), (colours or 1) // 2
        rows, cols, vals = [], [], []
        fields = sorted(set(agg.field.tolist())) if not self.dense else []
        for fi in fields:
            k = problem.unknowns[fi]
            layers = range(agg.n_layers) if problem.mask[k].ndim == 3 else [0]
            for L in layers:
                for a in range(nc):
                    for b in range(nc):
                        sel = (agg.field == fi) & (agg.L == L) & (agg.I % nc == a) & (agg.J % nc == b)
                        if not sel.any():
                            continue
                        yc = sel.astype(float)
                        c = agg.PT @ op(agg.P @ yc)
                        n_products += 1
                        nz_rows = np.flatnonzero(c != 0)
                        dI = (a - agg.I[nz_rows] + h) % nc - h
                        dJ = (b - agg.J[nz_rows] + h) % nc - h
                        sI = agg.I[nz_rows] + dI
                        sJ = agg.J[nz_rows] + dJ
                        if agg.cyclic:
                            sI = sI % agg.NX
                        ok = (sI >= 0) & (sI < agg.NX) & (sJ >= 0) & (sJ < agg.NY)
                        src = -np.ones(len(nz_rows), dtype=int)
                        src[ok] = agg.lookup[k][sI[ok], sJ[ok], L]
                        good = src >= 0
                        rows.append(nz_rows[good])
                        cols.append(src[good])
                        vals.append(c[nz_rows[good]])
        if not self.dense:
            self.Jt_c = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        self.n_products = n_products
        self.build_time = time.time() - t0
        # surface-pressure pins: one coarse p_s per basin (connected through the u, v rows)
        self.pins = np.zeros(0, dtype=int)
        if "ps" in agg.fields:
            ips = problem.unknowns.index("ps")
            ps_idx = np.flatnonzero(agg.field == ips)
            G = abs(self.Jt_c[ps_idx][:, ps_idx]) + abs(self.Jt_c[ps_idx] @ self.Jt_c[:, ps_idx])
            ncomp, labels = csgraph.connected_components(G, directed=False)
            self.pins = np.array([ps_idx[np.flatnonzero(labels == c)[0]] for c in range(ncomp)])
        if log:
            nnz = int(np.count_nonzero(self.Jt_c)) if self.dense else self.Jt_c.nnz
            log(f"   coarse operator{' (slaved velocities)' if self.slave else ''}{' (exact, dense)' if self.dense else ''}: {n} unknowns, {nnz} nonzeros, {n_products} probes, "
                f"{len(self.pins)} pinned, {self.build_time:.0f} s")  # fmt: skip

    def matrix(self, dtau):
        """A_c(dtau) = P^T P_tr P - D_c(dtau) Jt_c, pinned."""
        agg = self.agg
        d = np.where(agg.is_tracer, dtau, 1.0)
        if self.dense:
            A = -d[:, None] * self.Jt_c
            A[np.diag_indices(len(d))] += np.where(agg.is_tracer, agg.size, 0.0)
            for p in self.pins:
                A[p, :] = 0.0
                A[:, p] = 0.0
                A[p, p] = 1.0
            return A
        A = sp.diags(np.where(agg.is_tracer, agg.size, 0.0)) - sp.diags(d) @ self.Jt_c
        A = A.tolil()
        for p in self.pins:
            A.rows[p], A.data[p] = [p], [1.0]
        A = A.tocsc()
        for p in self.pins:  # and its column
            A[:, p] = 0.0
            A[p, p] = 1.0
        return A.tocsc()

    def check(self, dtau, rng=None):
        """Relative difference between A_c(dtau) y and P^T A(dtau) P y for a random coarse y
        (unpinned rows; should be ~1e-15 if J reaches no further than assumed)."""
        rng = rng or np.random.default_rng(0)
        agg = self.agg
        y = rng.standard_normal(agg.n_coarse)
        y[self.pins] = 0.0
        tr_f = agg.P @ agg.is_tracer.astype(float) > 0
        Py = agg.P @ y
        direct = agg.PT @ (np.where(tr_f, Py, 0.0) - np.where(tr_f, dtau, 1.0) * self.op(Py))
        Ay = np.where(agg.is_tracer, agg.size, 0.0) * y - np.where(agg.is_tracer, dtau, 1.0) * (self.Jt_c @ y)
        keep = np.ones(agg.n_coarse, dtype=bool)
        keep[self.pins] = False
        a, b = Ay[keep], direct[keep]
        return float(np.linalg.norm(a - b) / np.linalg.norm(b))


class TwoLevel:
    """Multiplicative two-level preconditioner in march.py's scaled variables."""

    def __init__(self, coarse, dtau, smoother, apply_A, post=False):
        self.coarse, self.smoother, self.apply_A, self.post = coarse, smoother, apply_A, post
        t0 = time.time()
        self.lu = factorise(coarse.matrix(dtau))
        self.factor_time = time.time() - t0

    def coarse_solve(self, r):
        agg = self.coarse.agg
        rc = agg.PT @ r
        rc[self.coarse.pins] = 0.0
        z = agg.P @ self.lu.solve(rc)
        if self.coarse.slave is not None:  # prolong with the balancing velocities and p_s
            z = z + self.coarse.slave(z)
        return z

    def __call__(self, r):
        z = self.smoother(r) if self.smoother is not None else np.zeros_like(r)
        z = z + self.coarse_solve(r - self.apply_A(z))
        if self.post and self.smoother is not None:
            z = z + self.smoother(r - self.apply_A(z))
        return z
