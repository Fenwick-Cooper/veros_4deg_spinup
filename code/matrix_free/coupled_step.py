"""
The matrix-free pseudo-time step for the competition entry's coupled solve: a drop-in
replacement for the sparse LU solve inside coupled_temperature_velocity.pseudo_time_solve
(argument linear_solve), so that the entry's rounds (code/spinup/spinup_from_init.py
--linear-solver matrix-free) run with everything else unchanged: the same closures, the
same convective switch, the same step control, the same Veros runs in between.

The step (I/dtau - J) dT = R is solved for (T, u, v, p_s) by GMRES on the matrix-free
operator of residual.py (form "unsplit", closures from the held turbulence energies, slopes
and closures frozen in J, no momentum advection: the operator of the entry's matrices),
preconditioned by "schur+exact+coarseS" (march.py): the momentum block solved exactly (sparse
ILU + dense surface-pressure Schur complement), the temperature Schur complement by
overlapping patch solves plus a coarse level on 2 x 2 columns x 15 layers with the
velocities slaved to the temperature. See count_iterations.py and probe_preconditioner.py
for how this was chosen.

The preconditioner depends on the state (the closures change with T). With rebuild_every 1
it is rebuilt for every new T; with rebuild_every N it is kept for N states (0: for the whole
solve, i.e. the round) and used, lagged, as the preconditioner of the operator at the new
state: GMRES still solves the current step, only the iteration count changes. If a lagged
preconditioner leaves GMRES unconverged after max_iter, it is rebuilt at the current state and
the step solved again. A rejected step retries the same T with half the dtau and reuses it.
refresh (e.g. ("patches",)) names pieces rebuilt at every new state even when the rest is
kept: tested on one 1-year step from the 4-year state, a preconditioner one state old took
~600 GMRES iterations against 60 fresh; rebuilding only the tracer patches (with the old
momentum solve inside them) brought it back to 61, so the momentum solve (dense p_s Schur,
~19 s) and the coarse level (~5 s) can be kept and the patches (~18 s) rebuilt.

    from matrix_free.coupled_step import MatrixFreeStep
    step = MatrixFreeStep(restart_file)        # the restart the solve starts from
    ctv.pseudo_time_solve(problem, T0, ..., linear_solve=step)
"""

import time

import numpy as np

from . import residual as mf
from .march import solve_step

UNKNOWNS = ("temp", "u", "v", "ps")


class MatrixFreeStep:
    def __init__(self, restart_file, precond="schur+exact+coarseS", rtol=1e-6, max_iter=300, check_lu=False,
                 exact_mode="ilu-dense-schur", log=print, rebuild_every=1, refresh=()):  # fmt: skip
        """restart_file: the Veros restart the coupled solve starts from (its turbulence
        energies are the ones held). check_lu: also solve each step by the entry's sparse LU
        and log the relative difference (diagnostic; doubles the cost)."""
        from veros_model import setup_model

        from .precondition import ExactMomentum

        ExactMomentum.mode = exact_mode
        self.precond, self.rtol, self.max_iter, self.check_lu, self.log = precond, rtol, max_iter, check_lu, log
        self.rebuild_every, self.refresh, self._pieces, self._age = rebuild_every, tuple(refresh), None, 0
        t0 = time.time()
        self.model = setup_model("mf_coupled_step", restart_file, 1)
        for d in self.model.state.diagnostics.values():
            d.sampling_frequency = d.output_frequency = 0.0
        self.problem = mf.SteadyProblem(
            self.model, form="unsplit", closures="energies", freeze=("slopes", "closures"), nonlinear_momentum=False,
            unknowns=UNKNOWNS,
        )  # fmt: skip
        self.x0 = {k: np.asarray(v) for k, v in self.problem.state_fields().items()}
        self._T = None
        self.records = []
        self.log(f"   matrix-free step: model set up in {time.time() - t0:.0f} s, precond {precond}, rtol {rtol:g}, max_iter {max_iter}, "
                 f"rebuild every {rebuild_every or 'round'}" + (f", refresh {'+'.join(self.refresh)} every state" if self.refresh else ""))  # fmt: skip

    def _state(self, old, T):
        """x = (T, steady circulation of T), with old's convective switch."""
        import coupled_temperature_velocity as ctv

        p = self.problem
        shape = p.mask["temp"].shape
        x = dict(self.x0)
        x["temp"] = T.reshape(shape).copy()
        u, v, _, ps = old.momentum.solve(ctv.bm.density(T, old.S, old.mask_t))  # old's closures are at T already
        x["u"], x["v"], x["ps"] = np.asarray(u).reshape(shape), np.asarray(v).reshape(shape), np.asarray(ps).reshape(shape[:2])
        conv = np.zeros(shape, dtype=bool)
        conv[..., :-1] = np.asarray(old.convecting).reshape(shape[0], shape[1], shape[2] - 1)
        p.convecting = conv  # the entry's switch, exactly
        self._T, self._x = T.copy(), x

    def _build(self, only=None):
        """The preconditioner pieces at the current x (only: rebuild just these pieces,
        keeping the others; the patches then slave the velocities with the kept momentum)."""
        from .coarse import Aggregation, CoarseOperator, make_slave
        from .march import Packer, Scaling
        from .patches import PatchSmoother
        from .precondition import ExactMomentum

        t0 = time.time()
        p, x = self.problem, self._x
        parts = self.precond.split("+")
        if only is not None:
            parts = [q for q in parts if {"exact": "momentum", "schur": "patches", "coarseS": "coarse"}.get(q) in only]
        keep = dict(self._pieces) if only is not None else {}
        mom = patches = coarse = None
        if "exact" in parts:
            mom = ExactMomentum(p, x, p.coefficients(x), log=None)
        mom = mom or keep.get("momentum")
        if "schur" in parts or "coarseS" in parts:
            pk, sc1 = Packer(p), Scaling(p, 1.0)
            _, Jx = p.linearize(x)

            def Jt(y):
                return pk.pack(Jx(pk.unpack(y, sc1.c)), sc1.w)

            if "schur" in parts:
                slave = make_slave(p, Jt, mom)
                patches = PatchSmoother(p, x, Jx=Jx, log=None, fields=("temp",), op=lambda y: Jt(y + slave(y)), dtype=np.float64)
            if "coarseS" in parts:
                coarse = CoarseOperator(p, x, agg=Aggregation(p, fields=("temp",)), Jx=Jx, log=None, momentum=mom)
        if only is None:
            self._pieces, self._age = dict(momentum=mom, patches=patches, coarse=coarse), 0
        else:
            new = dict(momentum=mom, patches=patches, coarse=coarse)
            self._pieces.update({k: new[k] for k in only if new[k] is not None})
        return time.time() - t0

    def __call__(self, old, T, R, dtau):
        """dT on the ocean cells of `old` (a ctv.CoupledProblem whose closures and convective
        switch are at T) for the pseudo-time step dtau (s); R is old's residual at T."""
        setup = 0.0
        if self._T is None or not np.array_equal(T, self._T):
            self._state(old, T)
            self._age += 1
            if self._pieces is None or (self.rebuild_every and self._age >= self.rebuild_every):
                setup = self._build()
            elif self.refresh:
                setup = self._build(only=self.refresh)
        p, x = self.problem, self._x
        oc = old.ocean
        F = p.residual(x)
        F = {k: np.asarray(v) for k, v in F.items()}
        F_diff = float(np.linalg.norm(F["temp"].ravel()[oc] - R[oc]) / np.linalg.norm(R[oc]))
        age = self._age
        dx, info = solve_step(p, x, dtau, precond=self.precond, rtol=self.rtol, max_iter=self.max_iter, F=F, **self._pieces)
        gmres, its, retried = info["wall"], info["iterations"], False
        if info["rel_residual"] > self.rtol and self._age > 0:  # lagged preconditioner not good enough: rebuild here
            setup += self._build()
            dx, info = solve_step(p, x, dtau, precond=self.precond, rtol=self.rtol, max_iter=self.max_iter, F=F, **self._pieces)
            gmres, its, retried = gmres + info["wall"], its + info["iterations"], True
        dT = np.asarray(dx["temp"]).ravel()[oc]
        rec = dict(dtau_years=dtau / (360 * 86400.0), iterations=its, rel=info["rel_residual"], setup=setup, factor=info["setup"],
                   gmres=gmres, F_vs_R=F_diff, precond_age=age, retried=retried)  # fmt: skip
        msg = (f"   matrix-free: {its} its{' (rebuilt and retried)' if retried else ''}, rel {info['rel_residual']:.1e}, "
               f"preconditioner {age} states old, setup {setup:.0f}+{info['setup']:.0f} s, GMRES {gmres:.0f} s, |F - R|/|R| {F_diff:.1e}")  # fmt: skip
        if self.check_lu:
            import scipy.sparse.linalg as spla

            t0 = time.time()
            J = old.jacobian(T, dt=dtau)
            n = int(oc.sum())
            dT_lu = spla.spsolve(J, np.concatenate([-R[oc], np.zeros(J.shape[0] - n)]))[:n]
            rec["err_vs_lu"] = float(np.linalg.norm(dT - dT_lu) / np.linalg.norm(dT_lu))
            rec["lu"] = time.time() - t0
            msg += f", err vs LU {rec['err_vs_lu']:.1e} (LU {rec['lu']:.0f} s)"
        self.records.append(rec)
        self.log(msg)
        return dT
