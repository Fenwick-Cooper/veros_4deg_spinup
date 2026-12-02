"""
Overlapping patch smoother for the coupled equations (march.py, precond "patch").

Why. In the coupled problem the velocities follow the density field with no time lag, and
the transport by those velocities is larger than the tracer operator itself, at the grid scale
as well as at large scales (README). A smoother that treats tracers and momentum separately
("column+exact") leaves that grid-scale error, and no coarse level can remove it. The smoother
has to solve tracers and velocities together. The standard way for such coupled saddle-point
systems is a Vanka-type smoother: small overlapping patches, each solved exactly with all of
its unknowns.

Patches. One per wet water column (i, j): T and S of the column, u on its east and west faces,
v on its north and south faces (all levels), and p_s of the column; ~500-700 unknowns. Each
face belongs to the patches on both sides, so neighbouring patches overlap by one face column.

Local matrices. A_P(dtau) = P_tr - D(dtau) Jt_P, Jt_P the rows and columns of Jt (J in
march.py's scaled variables at dtau = 1 s) of patch P. Jt_P is dense (w, the hydrostatic
pressure and the implicit vertical friction couple whole columns) and is found by probing:
Jt applied to unit vectors of one field at one level in columns `spacing` apart in both
directions. J reaches two columns sideways, so with spacing 5 the responses of different
probed unknowns never reach the same patch; check() verifies it. About
spacing^2 * (4 * levels + 1) products by J (11,525 at 4 degrees), done once per state x.
Jt_P is stored in single precision; the LU factors for each dtau in double.

Application: restricted additive Schwarz. Every unknown has one owner patch (its column; the
east and north faces belong to the column west and south of them). For a residual r,
    z[owned by P] = (A_P^-1 r[P])[owned by P]   for every patch P,
in march.py's scaled variables.
"""

import time
import warnings

import numpy as np
import scipy.linalg as sla


class PatchSmoother:
    def __init__(self, problem, x, Jx=None, spacing=5, log=None, dtype=np.float32, cache=None, fields=None, op=None):
        """dtype: storage of Jt_P. cache: an .npz file; if it exists the patch matrices are
        read from it instead of probing (it must be for the same problem, x, fields and op),
        otherwise they are written to it. fields: the unknowns the patches contain (default
        all); the others are left out (zero in the output). op: the operator whose patch
        blocks are taken, in place of Jt (SchurFactorisation: the slaved-velocity tracer
        operator)."""
        from .march import TRACERS, Packer, Scaling  # (avoid a circular import)

        t0 = time.time()
        self.problem = problem
        pk = Packer(problem)
        sc = Scaling(problem, 1.0)
        if Jx is None:
            _, Jx = problem.linearize(x)

        def Jt(y):
            return pk.pack(Jx(pk.unpack(y, sc.c)), sc.w)

        self.Jt = Jt
        self.op = op if op is not None else Jt
        pf = tuple(k for k in pk.keys if fields is None or k in fields)
        self.fields = pf
        nx, ny, nz = problem.shape
        cyclic = bool(problem.settings.enable_cyclic_x)
        # packed index of every unknown (-1 where dry)
        index, off = {}, 0
        for k, n in zip(pk.keys, pk.sizes):
            a = -np.ones(pk.mask[k].shape, dtype=np.int64)
            a[pk.mask[k]] = off + np.arange(n)
            index[k] = a
            off += n
        self.n = off
        self.is_tracer = np.zeros(off, dtype=bool)
        for k in TRACERS:
            if k in index:
                self.is_tracer[index[k][index[k] >= 0]] = True

        # patches and owners
        cols = np.argwhere(problem.mask["ps"])
        self.cols = cols
        self.idx, self.own = [], []
        owner = -np.ones(off, dtype=np.int64)
        for pid, (i, j) in enumerate(cols):
            owned, shared = [], []
            for k in TRACERS:
                if k in pf:
                    owned.append(index[k][i, j, :])
            if "u" in pf:
                owned.append(index["u"][i, j, :])
                iw = (i - 1) % nx if cyclic else i - 1
                if iw >= 0:
                    shared.append(index["u"][iw, j, :])
            if "v" in pf:
                owned.append(index["v"][i, j, :])
                if j >= 1:
                    shared.append(index["v"][i, j - 1, :])
            if "ps" in pf:
                owned.append(np.array([index["ps"][i, j]]))
            o = np.concatenate(owned)
            o = o[o >= 0]
            s = np.concatenate(shared) if shared else np.zeros(0, dtype=np.int64)
            s = s[s >= 0]
            owner[o] = pid
            self.idx.append(np.concatenate([o, s]))
            self.own.append(len(o))  # the first own[p] entries of idx[p] are owned by p
        in_pf = np.concatenate([np.full(n, k in pf) for k, n in zip(pk.keys, pk.sizes)])
        if (owner[in_pf] < 0).any():
            raise RuntimeError(f"{int((owner[in_pf] < 0).sum())} unknowns belong to no patch")
        # membership: the (patch, local position) pairs of every unknown (at most two)
        memb_p = -np.ones((off, 2), dtype=np.int64)
        memb_l = -np.ones((off, 2), dtype=np.int64)
        count = np.zeros(off, dtype=np.int64)
        for pid, idx in enumerate(self.idx):
            slot = count[idx]
            if (slot > 1).any():
                raise RuntimeError("an unknown in more than two patches")
            memb_p[idx, slot] = pid
            memb_l[idx, slot] = np.arange(len(idx))
            count[idx] += 1

        self.sizes = np.array([len(i) for i in self.idx])
        if cache is not None and __import__("os").path.exists(cache):
            data = np.load(cache)
            flat = data["Jt_P"]
            ends = np.cumsum(self.sizes**2)
            self.Jt_P = [flat[e - n * n : e].reshape(n, n).astype(dtype) for e, n in zip(ends, self.sizes)]
            self.n_products, self.build_time = 0, time.time() - t0
            if log:
                log(f"   patches: {len(self.idx)} read from {cache}")
            return
        # probing
        self.Jt_P = [np.zeros((len(idx), len(idx)), dtype=dtype) for idx in self.idx]
        I = np.arange(nx)[:, None]
        J = np.arange(ny)[None, :]
        n_products = 0
        for k in pf:
            m = pk.mask[k]
            levels = range(nz) if m.ndim == 3 else [None]
            for L in levels:
                ind = index[k][:, :, L] if L is not None else index[k]
                for a in range(spacing):
                    for b in range(spacing):
                        sel = ind[(I % spacing == a) & (J % spacing == b) & (ind >= 0)]
                        if len(sel) == 0:
                            continue
                        e = np.zeros(off)
                        e[sel] = 1.0
                        y = self.op(e)
                        n_products += 1
                        for slot in (0, 1):
                            g = sel[memb_p[sel, slot] >= 0]
                            for p, loc in zip(memb_p[g, slot], memb_l[g, slot]):
                                self.Jt_P[p][:, loc] = y[self.idx[p]]
        self.n_products = n_products
        self.build_time = time.time() - t0
        if cache is not None:
            np.savez(cache, Jt_P=np.concatenate([a.ravel() for a in self.Jt_P]))
        if log:
            log(f"   patches: {len(self.idx)} (sizes {self.sizes.min()}-{self.sizes.max()}, mean {self.sizes.mean():.0f}), "
                f"{n_products} probes, {sum(a.nbytes for a in self.Jt_P) / 1e9:.1f} GB, {self.build_time:.0f} s")  # fmt: skip

    def check(self, n=10, rng=None):
        """Largest relative difference, over n random patches, between Jt_P v and the patch
        rows of Jt applied to v (v random on the patch). ~1e-7 (single precision) if the
        probing is right."""
        rng = rng or np.random.default_rng(0)
        worst = 0.0
        for p in rng.choice(len(self.idx), size=min(n, len(self.idx)), replace=False):
            idx = self.idx[p]
            v = np.zeros(self.n)
            v[idx] = rng.standard_normal(len(idx))
            a = self.op(v)[idx]
            b = self.Jt_P[p].astype(float) @ v[idx]
            worst = max(worst, float(np.linalg.norm(a - b) / np.linalg.norm(a)))
        return worst

    def factor(self, dtau, log=None):
        """The smoother for this dtau: a function r -> z in march.py's scaled variables."""
        t0 = time.time()
        lus = []
        n_singular = 0
        for p, idx in enumerate(self.idx):
            tr = self.is_tracer[idx]
            A = -self.Jt_P[p].astype(float) * np.where(tr, dtau, 1.0)[:, None]
            A[np.arange(len(idx)), np.arange(len(idx))] += tr
            with warnings.catch_warnings():
                warnings.simplefilter("error", sla.LinAlgWarning)
                try:
                    lus.append(sla.lu_factor(A, check_finite=False))
                except sla.LinAlgWarning:
                    n_singular += 1
                    lus.append(sla.lu_factor(A + 1e-12 * np.abs(A).max() * np.eye(len(idx)), check_finite=False))
        smoother = _RAS(self, lus)
        smoother.factor_time = time.time() - t0
        if log:
            log(f"   patch LU factors for dtau {dtau / 86400:.0f} d: {smoother.factor_time:.0f} s"
                + (f", {n_singular} nearly singular patches (regularised)" if n_singular else ""))  # fmt: skip
        return smoother


class _RAS:
    """Restricted additive Schwarz with the patch LU factors."""

    def __init__(self, patches, lus):
        self.patches, self.lus = patches, lus

    def __call__(self, r):
        P = self.patches
        z = np.zeros(P.n)
        for idx, own, lu in zip(P.idx, P.own, self.lus):
            zp = sla.lu_solve(lu, r[idx], check_finite=False)
            z[idx[:own]] = zp[:own]
        return z


class SchurFactorisation:
    """
    Block factorisation of the coupled operator (march.py, precond "schur").

    Patches holding velocities fail (column patches: the patch solves return velocities ~100
    times too large, because the steady momentum balance is Coriolis-dominated with weak
    friction and a patch cuts off most of the Coriolis and pressure partners of its faces). So
    the velocities are solved globally, by the momentum preconditioner M (~A_mm^-1, e.g.
    ExactMomentum), and the patches hold only tracers, on the tracer Schur complement
        S_T = A_TT - A_Tm A_mm^-1 A_mT
    (the tracer operator including the flow each tracer change drives). With A in march.py's
    scaled variables, for a residual r = (r_T, r_m):
        y_m = M r_m
        z_T = S_T^-1 (r_T - A_Tm y_m)     approximately: patch smoother, then the coarse level
        z_m = M (r_m - A_mT z_T)
    S_T is applied as the tracer rows of A (v + slave(v)), slave(v) = -M A_mT v.
    Tracer solve (two-level, multiplicative): z = R r; z += P A_c^-1 P^T (r - S_T z), with R the
    tracer patch solves of S_T (PatchSmoother with fields T, S and op the slaved-velocity
    operator) and A_c the slaved-velocity coarse operator (coarse.py, "coarseS").
    Cost per application: about five products by A and three momentum solves.
    """

    def __init__(self, apply_A, momentum_s, is_tracer, smoother, coarse=None, dtau=None):
        from .coarse import factorise

        self.apply_A, self.momentum_s, self.is_tracer = apply_A, momentum_s, is_tracer
        self.smoother, self.coarse = smoother, coarse
        self.lu = factorise(coarse.matrix(dtau)) if coarse is not None else None

    def slave(self, v):
        return -self.momentum_s(np.where(self.is_tracer, 0.0, self.apply_A(v)))

    def S_T(self, v):
        return np.where(self.is_tracer, self.apply_A(v + self.slave(v)), 0.0)

    def tracer_solve(self, r):
        z = self.smoother(r)
        if self.lu is not None:
            agg = self.coarse.agg
            z = z + agg.P @ self.lu.solve(agg.PT @ (r - self.S_T(z)))
        return z

    def __call__(self, r):
        tr = self.is_tracer
        ym = self.momentum_s(np.where(tr, 0.0, r))
        zT = self.tracer_solve(np.where(tr, r - self.apply_A(ym), 0.0))
        zm = self.momentum_s(np.where(tr, 0.0, r - self.apply_A(zT)))
        return zT + zm
