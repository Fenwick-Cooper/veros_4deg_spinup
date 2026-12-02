"""
The steady-state equations of a Veros model, written with Veros's own kernels so that they
can be evaluated, and differentiated by JAX, without assembling a matrix. Works for any
Veros setup (any grid), e.g. the 1-degree model, its 4-degree version, or the competition's
4-degree model.

Unknowns (interior arrays, no halo; land values are ignored):

    temp, salt   (nx, ny, nz)   on T cells
    u, v         (nx, ny, nz)   on east and north faces
    ps           (nx, ny)       surface pressure / rho_0, on T columns

Residual F(x) = (F_temp, F_salt, F_u, F_v, F_ps). F = 0 is a steady state of Veros (for
the closures held fixed, see below):

    F_u, F_v   the momentum tendency of Veros's step, minus the surface pressure gradient:
               Coriolis (+ metric terms), wind stress, momentum advection, the hydrostatic
               pressure gradient, and the friction routine's tendency du_mix (implicit
               vertical friction, TEM friction if on, horizontal friction). Veros applies
               vertical friction implicitly, so its tendency is ((I - dt_mom A_v)^-1 - I)/dt_mom
               and not A_v; using the friction routine itself gives exactly Veros's operator
               (build_momentum_matrix.py at 4 degrees had to build it that way by hand).
               Veros's rigid lid (the streamfunction) is replaced by the surface pressure ps
               and the constraint F_ps: in a steady state the depth-mean tendency must be a
               gradient, and these are the same steady states.
    F_ps       the depth-integrated divergence, as Veros's vertical velocity at the surface
               (zero when the depth-integrated flow is non-divergent).
    F_temp, F_salt   two forms (argument `form`):
        "veros"    (Phi(T) - T) / dt_tracer, with Phi Veros's own tracer step (advection,
                   sources, isoneutral and GM diffusion, vertical mixing and surface fluxes,
                   in Veros's order) taken with Adams-Bashforth's previous tendency equal to
                   the current one (a forward-Euler step), so Phi depends on x alone. Its
                   zeros are exactly Veros's steady states.
        "unsplit"  the tendency with every term explicit (vertical diffusion with kappaH and
                   K_33 as flux divergences), as in the 4-degree matrices. Veros applies the
                   K_33 and kappaH parts one after the other and implicitly, so its steady
                   states differ from the zeros of this form by a splitting term of order
                   dt_tracer * D_33 * (vertical mixing tendency).

The velocities enter the tracer equations directly (w from continuity), so a pseudo-time
step that leaves 1/dt out of the momentum rows keeps u, v the steady circulation of the
current density, as at 4 degrees.

Closures (argument `closures`): the turbulence closures need a model integration and are
held fixed:
    "energies"       TKE and EKE fixed; kappaH, kappaM, K_gm, kappa_gm recomputed from them
                     and the stratification of x (what Veros does on the first step after a
                     change of state)
    "coefficients"   kappaH, kappaM, K_gm, kappa_gm, K_iso fixed at those of the base state
`convecting` (boolean (nx, ny, nz) on w levels, or None): where True, kappaH is raised to at
least kappa_conv, standing in for the TKE closure's response to static instability.
update_convection(x) sets it from the stratification of x (switched on where N^2 < 0, kept on
until N^2 exceeds nsqr_off), as the 4-degree solver did. The switch is held fixed in J unless
`conv_width` (delta, s^-2) is given: then F is unchanged (the switch keeps its value), but J
includes the response of a smooth switch s(N^2) = (1 - tanh(N^2 / delta)) / 2 at every wet
interface, dkappaH = (kappa_conv - kappaH_background) s'(N^2) dN^2: what the real switch (and
behind it the TKE closure) does when a perturbation makes a near-neutral interface unstable or
stable. Only interfaces with |N^2| of order delta respond.
`unknowns`: the fields solved for (default all five); the others are held at their values in
x. to_vector and from_vector use only these.
`freeze`: parts of the dependence on x to leave out of the derivative (values unchanged):
    "slopes"    the isoneutral slopes and diffusion tensor (as in the 4-degree Jacobian)
    "closures"  the coefficients computed from the energies

    import matrix_free.residual as mf      # BEFORE anything imports Veros
    problem = mf.SteadyProblem(model)       # model: a Veros setup, after model.setup()
    x = problem.state_fields()              # the model's current state as unknowns
    F = problem.residual(x)
    F, JdX = problem.jvp(x, dx)             # J @ dx, J the Jacobian of F at x
    c = problem.coefficients(x)             # N^2, kappaH, K_33 and surface-flux derivatives
"""

import os
import sys

os.environ["VEROS_USE_SPECIAL_TDMA"] = "0"  # Veros's TDMA custom call has no derivative
if "veros" in sys.modules:
    from veros import runtime_settings as _rs

    if getattr(_rs, "use_special_tdma", False):
        raise ImportError("import matrix_free.residual before Veros (it needs VEROS_USE_SPECIAL_TDMA=0)")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

jax.config.update("jax_enable_x64", True)

# Veros takes square roots of quantities clipped at zero (sqrt(max(0, N^2)), sqrt(tke)). At
# zero the derivative of sqrt is infinite and is multiplied by a zero tangent, giving NaN; it
# is given the derivative 0 there instead (values unchanged). Must be in place before Veros's
# kernels are first traced, hence the import order above.
_sqrt = jnp.sqrt


@jax.custom_jvp
def _safe_sqrt(x):
    return _sqrt(x)


@_safe_sqrt.defjvp
def _safe_sqrt_jvp(primals, tangents):
    (x,), (dx,) = primals, tangents
    y = _sqrt(x)
    positive = x > 0
    return y, jnp.where(positive, 0.5 / jnp.where(positive, y, 1.0), 0.0) * dx


def _sqrt_patched(x, *args, **kwargs):
    if args or kwargs or not isinstance(x, (jax.Array, jax.core.Tracer)) or not jnp.issubdtype(jnp.result_type(x), jnp.floating):
        return _sqrt(x, *args, **kwargs)
    return _safe_sqrt(x)


jnp.sqrt = _sqrt_patched

UNKNOWNS = ("temp", "salt", "u", "v", "ps")
CLOSURE_FIELDS = ("kappaH", "kappaM", "K_gm", "kappa_gm", "K_iso")
SLOPE_FIELDS = ("K_11", "K_22", "K_33", "Ai_ez", "Ai_nz", "Ai_bx", "Ai_by")


def vertical_diffusion(tr, kappa, mask, dzt, dzw):
    """Tendency d/dz(kappa d tr/dz) on T cells, (nx, ny, nz) interior arrays, z from the
    bottom: kappa on the w level above each cell; no flux through the bottom of a column or
    the surface. Explicit form of the operator Veros's vertmix_tempsalt (kappaH) and
    isoneutral _calc_implicit_part (K_33) apply implicitly."""
    flux = kappa[..., :-1] * (tr[..., 1:] - tr[..., :-1]) / dzw[:-1] * mask[..., 1:] * mask[..., :-1]
    out = jnp.zeros_like(tr)
    out = out.at[..., :-1].add(flux / dzt[:-1])
    out = out.at[..., 1:].add(-flux / dzt[1:])
    return out


class SteadyProblem:
    """The steady-state residual of a Veros model and its derivatives (see module docstring)."""

    def __init__(
        self, model, form="veros", closures="energies", freeze=(), nonlinear_momentum=True, kappa_conv=10.0,
        unknowns=UNKNOWNS, conv_width=None,
    ):  # fmt: skip
        if set(unknowns) - set(UNKNOWNS):
            raise ValueError(f"unknown unknowns {set(unknowns) - set(UNKNOWNS)}")
        self.unknowns = tuple(k for k in UNKNOWNS if k in unknowns)
        if form not in ("veros", "unsplit"):
            raise ValueError(f"unknown form {form!r}")
        if closures not in ("energies", "coefficients"):
            raise ValueError(f"unknown closures {closures!r}")
        if set(freeze) - {"slopes", "closures"}:
            raise ValueError(f"unknown freeze {set(freeze) - {'slopes', 'closures'}}")
        self.model, self.state = model, model.state
        self.vs, self.settings = model.state.variables, model.state.settings
        s = self.settings
        for name in ("enable_hor_diffusion", "enable_biharmonic_mixing", "enable_idemix"):
            if getattr(s, name, False):
                raise NotImplementedError(f"{name} is not handled")
        self.form, self.closures, self.freeze = form, closures, set(freeze)
        self.nonlinear_momentum, self.kappa_conv, self.conv_width = nonlinear_momentum, kappa_conv, conv_width
        self._compiled = {}
        self._convecting = None
        vs = self.vs
        self.tau, self.taum1, self.taup1 = int(vs.tau), int(vs.taum1), int(vs.taup1)
        self.base = dict(vs.items())
        self.dzt, self.dzw = jnp.asarray(vs.dzt), jnp.asarray(vs.dzw)
        self.mask = {
            "temp": np.asarray(vs.maskT)[2:-2, 2:-2] > 0,
            "u": np.asarray(vs.maskU)[2:-2, 2:-2] > 0,
            "v": np.asarray(vs.maskV)[2:-2, 2:-2] > 0,
        }
        self.mask["salt"] = self.mask["temp"]
        self.mask["ps"] = self.mask["temp"][:, :, -1]
        self.shape = self.mask["temp"].shape

    @property
    def convecting(self):
        return self._convecting

    @convecting.setter
    def convecting(self, mask):
        self._convecting = None if mask is None else np.asarray(mask, dtype=bool)

    def _conv_arg(self):
        # passed to the compiled functions as an argument, so changing it does not recompile
        return jnp.zeros(self.shape) if self._convecting is None else jnp.asarray(self._convecting, dtype=float)

    def update_convection(self, x, nsqr_off=1e-8):
        """Set the convective switch from the stratification of x: on at every wet interface
        where N^2 < 0, and kept on where it was on until N^2 exceeds nsqr_off (so that it does
        not flicker). Returns the number of interfaces switched on."""
        nsqr = np.asarray(self.coefficients(x)["Nsqr"])
        m = self.mask["temp"]
        wet = np.zeros(self.shape, dtype=bool)
        wet[..., :-1] = m[..., :-1] & m[..., 1:]
        old = np.zeros(self.shape, dtype=bool) if self._convecting is None else self._convecting
        self.convecting = wet & ((nsqr < 0) | (old & (nsqr < nsqr_off)))
        return int(self.convecting.sum())

    # ---- the unknowns ---------------------------------------------------------------
    def state_fields(self):
        """The base state as unknowns (ps = 0: Veros has no surface pressure)."""
        b, tau = self.base, self.tau
        x = {k: jnp.asarray(b[k][2:-2, 2:-2, :, tau]) for k in ("temp", "salt", "u", "v")}
        x["ps"] = jnp.zeros(self.shape[:2])
        return x

    def to_vector(self, x):
        """Flat vector of the wet entries of the unknowns, in the order of UNKNOWNS."""
        return jnp.concatenate([jnp.asarray(x[k])[self.mask[k]] for k in self.unknowns])

    def from_vector(self, vec):
        """Dict of the unknowns (zero on land) from a flat vector."""
        out, i = {}, 0
        for k in self.unknowns:
            m = self.mask[k]
            n = int(m.sum())
            out[k] = jnp.zeros(m.shape).at[m].set(vec[i : i + n])
            i += n
        return out

    # ---- evaluation -----------------------------------------------------------------
    def _restore(self):
        with self.vs.unlock():
            for k, v in self.base.items():
                setattr(self.vs, k, v)

    def _with_halo(self, interior, base_level, mask):
        from veros.core.utilities import enforce_boundaries

        full = base_level.at[2:-2, 2:-2].set(jnp.where(mask, interior, base_level[2:-2, 2:-2]))
        return enforce_boundaries(full, self.settings.enable_cyclic_x)

    def _set_fields(self, x):
        vs, b, tau = self.vs, self.base, self.tau
        for k in ("temp", "salt", "u", "v"):
            level = self._with_halo(jnp.asarray(x[k]), b[k][..., tau], self.mask[k])
            setattr(vs, k, jnp.stack([level, level, level], axis=-1))

    def _prepare(self, x, conv):
        """Set Veros's variables for x: fields, w, density, forcing, closures, convective
        switch (conv: float array, 1 where on). Call inside vs.unlock() and try/finally."""
        from veros.core import eke, momentum, thermodynamics, tke

        vs, st = self.vs, self.state
        sg = jax.lax.stop_gradient
        self._set_fields(x)
        # w from continuity (Veros's kernel reads u, v at taup1)
        vs.update(momentum.vertical_velocity_kernel(st))
        vs.w = jnp.stack([vs.w[..., self.taup1]] * 3, axis=-1)
        for n in (self.taum1, self.tau, self.taup1):
            vs.update(thermodynamics.calc_eq_of_state(st, n))
        self.model.set_forcing(st)
        if self.closures == "energies":
            eke.set_eke_diffusivities(st)
            tke.set_tke_diffusivities(st)
        if "closures" in self.freeze:
            for k in CLOSURE_FIELDS:
                if k in self.base:  # (inactive variables are not in the state)
                    setattr(vs, k, sg(getattr(vs, k)))
        on = jnp.zeros(vs.kappaH.shape, dtype=bool).at[2:-2, 2:-2].set(conv > 0)
        kappa_bg = vs.kappaH
        vs.kappaH = jnp.where(on, jnp.maximum(vs.kappaH, self.kappa_conv), vs.kappaH)
        if self.conv_width:
            # value 0, derivative s'(N^2) dN^2: F unchanged, J sees the switch respond
            m = np.asarray(self.mask["temp"])
            wet = np.zeros(vs.kappaH.shape, dtype=bool)
            wet[2:-2, 2:-2, :-1] = m[..., :-1] & m[..., 1:]
            sw = 0.5 * (1.0 - jnp.tanh(vs.Nsqr[..., self.tau] / self.conv_width))
            dsw = jnp.where(wet, sw - sg(sw), 0.0)
            vs.kappaH = vs.kappaH + sg(jnp.maximum(self.kappa_conv - kappa_bg, 0.0)) * dsw

    def _coefficients(self, x, conv):
        """N^2, kappaH (with the switch) and K_33 at x, and the derivatives of the surface
        fluxes forc_temp_surface, forc_salt_surface with respect to the top-level T and S."""
        from veros.core import isoneutral

        vs, st, s = self.vs, self.state, self.settings
        self._restore()
        try:
            with vs.unlock():
                self._prepare(x, conv)
                out = {
                    "Nsqr": vs.Nsqr[2:-2, 2:-2, :, self.tau], "kappaH": vs.kappaH[2:-2, 2:-2],
                    "kappaM": vs.kappaM[2:-2, 2:-2], "w": vs.w[2:-2, 2:-2, :, self.tau],
                }  # fmt: skip
                if s.enable_neutral_diffusion:
                    vs.update(isoneutral.isoneutral_diffusion_pre(st))
                    for k in ("K_11", "K_22", "K_33"):
                        out[k] = getattr(vs, k)[2:-2, 2:-2]
                else:
                    for k in ("K_11", "K_22", "K_33"):
                        out[k] = jnp.zeros(self.shape)
        finally:
            self._restore()

        def flux(T, S):
            self._restore()
            try:
                with vs.unlock():
                    self._set_fields(dict(x, temp=T, salt=S))
                    self.model.set_forcing(st)
                    return vs.forc_temp_surface[2:-2, 2:-2], vs.forc_salt_surface[2:-2, 2:-2]
            finally:
                self._restore()

        T, S = jnp.asarray(x["temp"]), jnp.asarray(x["salt"])
        one = jnp.ones_like(T)
        out["dQT_dT"] = jax.jvp(lambda T: flux(T, S)[0], (T,), (one,))[1]
        out["dQS_dS"] = jax.jvp(lambda S: flux(T, S)[1], (S,), (one,))[1]
        return out

    def _evaluate(self, x, conv):
        """F(x) as a dict of interior arrays. Sets Veros's variables, runs the kernels, and
        puts the base state back."""
        from veros.core import friction, momentum, thermodynamics
        from veros.core.external import solve_stream

        vs = self.vs
        self._restore()
        try:
            with vs.unlock():
                self._prepare(x, conv)
                F = self._momentum_residual(x, momentum, friction, solve_stream)
                F.update(self._tracer_residual(thermodynamics))
        finally:
            self._restore()
        return F

    def _momentum_residual(self, x, momentum, friction, solve_stream):
        vs, st, tau = self.vs, self.state, self.tau
        vs.du = jnp.zeros_like(vs.du)
        vs.dv = jnp.zeros_like(vs.dv)
        vs.du_mix = jnp.zeros_like(vs.du_mix)
        vs.dv_mix = jnp.zeros_like(vs.dv_mix)
        if self.nonlinear_momentum:
            vs.update(momentum.tend_coriolisf(st))
        else:  # the metric terms are proportional to tan(latitude)
            tantr = vs.tantr
            vs.tantr = jnp.zeros_like(tantr)
            vs.update(momentum.tend_coriolisf(st))
            vs.tantr = tantr
        vs.update(momentum.tend_tauxyf(st))
        if self.nonlinear_momentum:
            vs.update(momentum.momentum_advection(st))
        friction.friction(st)
        update, _ = solve_stream.prepare_forcing(st)  # adds the hydrostatic pressure gradient
        vs.update(update)
        du = vs.du[2:-2, 2:-2, :, tau] + vs.du_mix[2:-2, 2:-2]
        dv = vs.dv[2:-2, 2:-2, :, tau] + vs.dv_mix[2:-2, 2:-2]

        ps = jnp.zeros(vs.p_hydro.shape[:2])
        ps = ps.at[2:-2, 2:-2].set(jnp.where(self.mask["ps"], jnp.asarray(x["ps"]), 0.0))
        from veros.core.utilities import enforce_boundaries

        ps = enforce_boundaries(ps, self.settings.enable_cyclic_x)
        gx = (ps[3:-1, 2:-2] - ps[2:-2, 2:-2]) / (vs.cost[None, 2:-2] * vs.dxu[2:-2, None])
        gy = (ps[2:-2, 3:-1] - ps[2:-2, 2:-2]) / vs.dyu[None, 2:-2]
        return {
            "u": jnp.where(self.mask["u"], du - gx[..., None], 0.0),
            "v": jnp.where(self.mask["v"], dv - gy[..., None], 0.0),
            "ps": jnp.where(self.mask["ps"], vs.w[2:-2, 2:-2, -1, tau], 0.0),
        }

    def _tracer_residual(self, thermodynamics):
        from veros.core import diffusion, isoneutral

        vs, st, s = self.vs, self.state, self.settings
        tau, taup1 = self.tau, self.taup1
        sg = jax.lax.stop_gradient
        dt = s.dt_tracer
        m = self.mask["temp"]
        T0, S0 = vs.temp[..., tau], vs.salt[..., tau]
        adv_T = thermodynamics.advect_tracer(st, vs.temp[..., tau])
        adv_S = thermodynamics.advect_tracer(st, vs.salt[..., tau])

        def pre():
            if s.enable_neutral_diffusion:
                vs.update(isoneutral.isoneutral_diffusion_pre(st))
                if "slopes" in self.freeze:
                    for k in SLOPE_FIELDS:
                        setattr(vs, k, sg(getattr(vs, k)))

        if self.form == "veros":
            vs.temp = vs.temp.at[..., taup1].set(T0 + dt * adv_T * vs.maskT)
            vs.salt = vs.salt.at[..., taup1].set(S0 + dt * adv_S * vs.maskT)
            if s.enable_tempsalt_sources:
                vs.update(diffusion.tempsalt_sources(st))
            if s.enable_neutral_diffusion:
                vs.dtemp_iso = jnp.zeros_like(vs.dtemp_iso)
                vs.dsalt_iso = jnp.zeros_like(vs.dsalt_iso)
                pre()
                isoneutral.isoneutral_diffusion(st, tr=vs.temp, istemp=True)
                isoneutral.isoneutral_diffusion(st, tr=vs.salt, istemp=False)
                if s.enable_skew_diffusion:
                    isoneutral.isoneutral_skew_diffusion(st, tr=vs.temp, istemp=True)
                    isoneutral.isoneutral_skew_diffusion(st, tr=vs.salt, istemp=False)
            vs.update(thermodynamics.vertmix_tempsalt(st))
            FT = (vs.temp[2:-2, 2:-2, :, taup1] - T0[2:-2, 2:-2]) / dt
            FS = (vs.salt[2:-2, 2:-2, :, taup1] - S0[2:-2, 2:-2]) / dt
        else:
            from veros.core.isoneutral.diffusion import _calc_explicit_part, _calc_tracer_fluxes

            FT, FS = adv_T[2:-2, 2:-2], adv_S[2:-2, 2:-2]
            if s.enable_tempsalt_sources:
                FT = FT + (vs.temp_source * vs.maskT)[2:-2, 2:-2]
                FS = FS + (vs.salt_source * vs.maskT)[2:-2, 2:-2]
            kappa = vs.kappaH[2:-2, 2:-2]
            if s.enable_neutral_diffusion:
                pre()
                kappa = kappa + vs.K_33[2:-2, 2:-2]
                terms = [(vs.K_iso, 0.0, True)]
                if s.enable_skew_diffusion:
                    terms.append((0.0, vs.K_gm, False))
                for K_iso, K_skew, iso in terms:
                    for name, tr in (("T", vs.temp), ("S", vs.salt)):
                        fe, fn, ft = _calc_tracer_fluxes(st, tr, K_iso, K_skew, iso=iso)
                        d = _calc_explicit_part(st, fe, fn, ft)[2:-2, 2:-2]
                        if name == "T":
                            FT = FT + d
                        else:
                            FS = FS + d
            FT = FT + vertical_diffusion(T0[2:-2, 2:-2], kappa, m, self.dzt, self.dzw)
            FS = FS + vertical_diffusion(S0[2:-2, 2:-2], kappa, m, self.dzt, self.dzw)
            FT = FT.at[..., -1].add(vs.forc_temp_surface[2:-2, 2:-2] / self.dzt[-1])
            FS = FS.at[..., -1].add(vs.forc_salt_surface[2:-2, 2:-2] / self.dzt[-1])
        return {"temp": jnp.where(m, FT, 0.0), "salt": jnp.where(m, FS, 0.0)}

    # ---- public ---------------------------------------------------------------------
    # Both are compiled as one JAX function each on first use (seconds at 4 degrees); this
    # is about 1.5 times faster than calling Veros's kernels one by one.
    # The convective switch is an argument, so changing it does not compile again.
    def _function(self, name):
        if name not in self._compiled:
            if name == "residual":
                self._compiled[name] = jax.jit(lambda primals, conv: self._evaluate(dict(zip(UNKNOWNS, primals)), conv))
            elif name == "linearize":
                self._compiled[name] = jax.jit(
                    lambda primals, conv: jax.linearize(lambda *a: self._evaluate(dict(zip(UNKNOWNS, a)), conv), *primals)
                )
            elif name == "apply_linear":  # the linearised function is a pytree: compiled once
                self._compiled[name] = jax.jit(lambda f_lin, tangents: f_lin(*tangents))
            elif name == "jvp":

                def f(primals, tangents, conv):
                    return jax.jvp(lambda *a: self._evaluate(dict(zip(UNKNOWNS, a)), conv), primals, tangents)

                self._compiled[name] = jax.jit(f)
            else:
                self._compiled[name] = jax.jit(lambda primals, conv: self._coefficients(dict(zip(UNKNOWNS, primals)), conv))
        return self._compiled[name]

    def _primals(self, x):
        return tuple(jnp.asarray(x[k]) for k in UNKNOWNS)

    def residual(self, x):
        """F(x), a dict over all five fields (x: dict of all five)."""
        return self._function("residual")(self._primals(x), self._conv_arg())

    def jvp(self, x, dx):
        """(F(x), J dx). dx: dict of tangents (missing fields, and fields that are not
        unknowns, are zero)."""
        primals = self._primals(x)
        tangents = tuple(
            jnp.asarray(dx[k]) if (k in dx and k in self.unknowns) else jnp.zeros_like(p) for k, p in zip(UNKNOWNS, primals)
        )
        return self._function("jvp")(primals, tangents, self._conv_arg())

    def linearize(self, x):
        """(F(x), Jx) with Jx(dx) = J dx (dx: dict as for jvp). Cheaper than jvp when J is
        applied many times at the same x (GMRES): F and the intermediate values are computed
        once."""
        F, f_lin = self._function("linearize")(self._primals(x), self._conv_arg())
        apply = self._function("apply_linear")

        def Jx(dx):
            tangents = tuple(
                jnp.asarray(dx[k]) if (k in dx and k in self.unknowns) else jnp.zeros(self._shape_of(k)) for k in UNKNOWNS
            )
            return apply(f_lin, tangents)

        return F, Jx

    def _shape_of(self, k):
        return self.shape[:2] if k == "ps" else self.shape

    def coefficients(self, x):
        """Dict of interior arrays at x: Nsqr (w levels), kappaH (with the convective switch),
        kappaM, w (vertical velocity at the top of each cell), K_11, K_22, K_33, and dQT_dT, dQS_dS, the derivatives of the surface fluxes (forc_temp_surface,
        forc_salt_surface; units of flux per degC or per g/kg) with respect to the top-level
        temperature and salinity of the same column."""
        return self._function("coefficients")(self._primals(x), self._conv_arg())
