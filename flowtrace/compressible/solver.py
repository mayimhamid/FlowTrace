r"""Density-based finite-volume solver for compressible flow (Euler / laminar Navier-Stokes).

Conservative variables Q = (rho, rho u, rho E) on cell centres of any polygonal / polyhedral
mesh (2-D, 3-D, or 2-D axisymmetric with x the axis and y the radius, as in Fluent).

* inviscid flux: HLLC (Toro), wave speeds from Roe averages (Einfeldt);
* second order: MUSCL reconstruction of the primitive variables (T, u, p) with
  least-squares gradients and a Venkatakrishnan (or Barth-Jespersen) limiter, falling back
  to first order on any face where the reconstruction would lose positivity;
* viscous flux (optional): constant or Sutherland viscosity, face gradients from averaged cell
  gradients with a directional correction, Fourier heat flux with a constant Prandtl number;
* time: transient SSP-RK3 with a global time step, or steady-state with a local time step,
  either explicit (SSP-RK3) or matrix-free implicit Euler: the first-order Rusanov Jacobian
  is applied with Jacobi sweeps, so every operation is a face or cell loop (vectorised here,
  one kernel per loop on the GPU) and the CFL number can grow to O(10-100);
* boundary conditions by ghost states: pressure inlet (p0, T0), pressure outlet, slip and
  no-slip walls (adiabatic or isothermal), symmetry/axis, characteristic far field, velocity
  and supersonic inlets.

Runs unchanged on NumPy or CuPy arrays (``backend.xp``).
"""

from __future__ import annotations

import math
import time
from collections import defaultdict
from typing import Dict

import numpy as np

from ..hardware.backend import get_backend
from ..mesh.unstructured import UnstructuredMesh
from ..unstructured.fvmesh import FVMesh
from .case import FLUENT_TO_COMP, CompBC, CompressibleCase

WALL, SLIP, P_IN, P_OUT, FARFIELD, V_IN, SUP_IN = range(7)
_CODES = {"wall": WALL, "slip-wall": SLIP, "symmetry": SLIP, "pressure-inlet": P_IN, "pressure-outlet": P_OUT,
          "far-field": FARFIELD, "velocity-inlet": V_IN, "supersonic-inlet": SUP_IN}


def _scatter_max(xp, out, idx, vals):
    if xp is np:
        np.maximum.at(out, idx, vals)
    else:
        import cupyx  # type: ignore

        cupyx.scatter_max(out, idx, vals)


def _scatter_min(xp, out, idx, vals):
    if xp is np:
        np.minimum.at(out, idx, vals)
    else:
        import cupyx  # type: ignore

        cupyx.scatter_min(out, idx, vals)


class WeissSmithLowMachPreconditioner:
    """
    Weiss-Smith time-derivative preconditioning and preconditioned HLLC
    Riemann flux for all-speed compressible flows.
    """

    def __init__(self, gamma: float = 1.4, u_cut_ratio: float = 1e-4):
        self.gamma = gamma
        self.gm1 = gamma - 1.0
        self.u_cut_ratio = u_cut_ratio

    def compute_beta(
        self,
        rho: np.ndarray,
        u_vel: np.ndarray,
        v_vel: np.ndarray,
        w_vel: np.ndarray,
        p: np.ndarray,
        mu_eff: np.ndarray,
        dx: np.ndarray,
        u_ref_global: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Computes local Weiss-Smith preconditioning parameter beta = (U_r / c)^2."""
        speed2 = u_vel**2 + v_vel**2 + w_vel**2
        c2 = np.maximum(self.gamma * p / np.maximum(rho, 1e-12), 1e-12)
        beta = self.reference_beta(np, speed2, c2, rho, mu_eff, dx, u_ref_global)
        return beta, np.sqrt(c2)

    def reference_beta(self, xp, speed2, sound2, rho, mu_eff, dx, u_ref=0.0):
        """U_r^2/c^2 with viscous and acoustic stagnation cutoffs."""
        viscous_speed = mu_eff / (rho * dx)
        floor2 = xp.maximum(1e-5 * sound2, (self.u_cut_ratio * u_ref) ** 2)
        return xp.minimum(1.0, xp.maximum(xp.maximum(speed2, viscous_speed**2), floor2) / sound2)

    def primitive_matrix(self, rho, velocity, temperature, gas_constant, beta, k=0.0):
        """Direct ideal-gas Weiss-Smith matrix for (p_eff, u, T) with frozen k."""
        cp = self.gamma * gas_constant / self.gm1
        effective_rt = gas_constant * temperature + (2.0 / 3.0) * k
        c2 = self.gamma * effective_rt
        rho_t = -rho * gas_constant / effective_rt
        theta = 1.0 / (beta * c2) - rho_t / (rho * cp)
        enthalpy = cp * temperature + 0.5 * np.sum(velocity**2, axis=1) + (5.0 / 3.0) * k
        nvar = velocity.shape[1] + 2
        matrix = np.zeros((len(rho), nvar, nvar), dtype=np.result_type(rho, velocity, temperature, np.float32))
        matrix[:, 0, 0] = theta
        matrix[:, 0, -1] = rho_t
        matrix[:, 1:-1, 0] = theta[:, None] * velocity
        matrix[:, 1:-1, 1:-1] = rho[:, None, None] * np.eye(nvar - 2)
        matrix[:, 1:-1, -1] = rho_t[:, None] * velocity
        matrix[:, -1, 0] = theta * enthalpy - 1.0
        matrix[:, -1, 1:-1] = rho[:, None] * velocity
        matrix[:, -1, -1] = rho_t * enthalpy + rho * cp
        return matrix

    def precondition_residual(
        self,
        U: np.ndarray,
        residual: np.ndarray,
        beta: np.ndarray,
        *, xp=np, k=None,
    ) -> np.ndarray:
        """
        Applies (dU/dQ_p) Gamma_U^{-1} to the conservative residual.
        U, residual have shape (n_cells, nvar): [rho, rho*u..., rho*E].
        """
        dim = U.shape[1] - 2
        rho = U[:, 0]
        inv_rho = 1.0 / xp.maximum(rho, 1e-12)
        u = U[:, 1:1 + dim] * inv_rho[:, None]
        E = U[:, -1] * inv_rho

        ke = 0.5 * xp.sum(u * u, axis=1)
        k = 0.0 if k is None else k
        p_eff_over_rho = self.gm1 * (E - ke - k) + (2.0 / 3.0) * k
        c2 = self.gamma * p_eff_over_rho
        H = E + p_eff_over_rho

        coeff = self.gm1 / xp.maximum(c2, 1e-12)
        r_dot_res = coeff * (
            (ke - k + (2.0 / (3.0 * self.gm1)) * k) * residual[:, 0]
            - xp.sum(u * residual[:, 1:1 + dim], axis=1)
            + residual[:, -1]
        )

        factor = (1.0 - beta) * r_dot_res
        prec_res = residual.copy()
        prec_res[:, 0] -= factor
        for d in range(dim):
            prec_res[:, 1 + d] -= factor * u[:, d]
        prec_res[:, -1] -= factor * H
        return prec_res


class CompressibleSolver:
    def __init__(self, mesh: UnstructuredMesh, case: CompressibleCase, backend=None):
        t0 = time.perf_counter()
        self.mesh, self.case = mesh, case
        self.be = backend if backend is not None else get_backend(case.backend)
        xp = self.xp = self.be.xp
        self.dtype = np.dtype(np.float32 if case.precision == "fp32" else np.float64)
        self.fv = fv = FVMesh(mesh, self.be, self.dtype, cell_order=case.cell_order)
        self.dim = dim = mesh.dim
        if case.turbulence == "smagorinsky" and dim != 3:
            raise ValueError("Smagorinsky LES requires a three-dimensional mesh")
        if case.axisymmetric and dim != 2:
            raise ValueError("axisymmetric cases need a 2-D mesh (x = axis, y = radius)")
        self.nc, self.nvar = mesh.n_cells, dim + 2
        g = case.gas
        self.gamma, self.R = g.gamma, g.R
        h = self.be.to_numpy
        # geometry: unit normals and (axisymmetric: radius-weighted) areas and volumes
        A = xp.sqrt(xp.sum(fv.S * fv.S, axis=1))
        Ab = xp.sqrt(xp.sum(fv.Sb * fv.Sb, axis=1))
        self.n_i, self.n_b = fv.S / A[:, None], fv.Sb / Ab[:, None]
        self.vol_planar = fv.vol
        if case.axisymmetric:
            ylo = float(h(fv.xc)[:, 1].min())
            if ylo < -1e-12 * max(1.0, float(h(fv.xc)[:, 1].max())):
                raise ValueError("axisymmetric mesh must lie in y >= 0 (y is the radius)")
            self.A_i = A * xp.maximum(fv.xf[:, 1], 0.0)
            self.A_b = Ab * xp.maximum(fv.xfb[:, 1], 0.0)
            self.V = fv.vol * fv.xc[:, 1]
        else:
            self.A_i, self.A_b, self.V = A, Ab, fv.vol
        # cell size for the limiter threshold and the viscous spectral radius
        self.h = fv.vol ** (1.0 / dim)
        self.d_len = xp.sqrt(xp.sum(fv.d * fv.d, axis=1))
        self._tiny = float(np.finfo(self.dtype).tiny)
        self.db_len = xp.maximum(xp.abs(xp.sum(fv.db * self.n_b, axis=1)), self._tiny)
        self._build_boundaries()
        self.low_mach = getattr(case, "low_mach", False)
        self._dual_dt = float(case.dt) if (case.time == "transient" and case.dt is not None) else None
        self.u_cut_ratio = getattr(case, "u_cut_ratio", 1e-4)
        self.preconditioner = WeissSmithLowMachPreconditioner(self.gamma, self.u_cut_ratio)
        self.flux_kernel = self._pick_flux_kernel()
        # initial field
        u0 = (list(case.init_velocity) + [0.0] * 3)[:dim]
        W = np.zeros((self.nc, self.nvar))
        W[:, 0] = case.init_p / (self.R * case.init_T)
        W[:, 1:1 + dim] = u0
        W[:, -1] = case.init_p
        self.turb = None
        self.Q = self.cons(xp.asarray(W, dtype=self.dtype))
        self.iteration = 0
        self.time = 0.0
        self.cfl = case.cfl
        self.converged = False
        self.timers: Dict[str, float] = defaultdict(float)
        self._res0: Dict[str, float] = {}
        self._last_res: Dict[str, float] = {}
        self._prev_rmax = math.inf
        self.history = []
        self.mdot_i = xp.zeros(fv.P.shape[0], dtype=self.dtype)
        self.mdot_b = xp.zeros(fv.n_bf, dtype=self.dtype)
        self.W_last = self.prim(self.Q)
        if case.turbulence == "k-omega-sst":
            from .sst import CompressibleSST

            self.turb = CompressibleSST(self)
            self.Q[:, -1] += self.Q[:, 0] * self.turb.k
        self.setup_seconds = time.perf_counter() - t0

    def initialize(self, rho, velocity, p) -> None:
        """Set the field from cell values (arrays or scalars) of density, velocity (nc, dim) and pressure."""
        xp, d = self.xp, self.dim
        W = np.zeros((self.nc, self.nvar))
        W[:, 0] = np.broadcast_to(np.asarray(rho, dtype=float), (self.nc,))
        W[:, 1:1 + d] = np.broadcast_to(np.asarray(velocity, dtype=float), (self.nc, d))
        W[:, -1] = np.broadcast_to(np.asarray(p, dtype=float), (self.nc,))
        self.Q = self.cons(xp.asarray(self.fv.to_internal(W), dtype=self.dtype))

    # ------------------------------------------------------------------ state conversion
    def prim(self, Q, k=None):
        xp, g, d = self.xp, self.gamma, self.dim
        rho = Q[:, 0]
        u = Q[:, 1:1 + d] / rho[:, None]
        if k is None:
            k = self.turb.k if self.turb is not None else 0.0
        p = (g - 1.0) * (Q[:, -1] - rho * (0.5 * xp.sum(u * u, axis=1) + k))
        return xp.concatenate([rho[:, None], u, p[:, None]], axis=1)

    def cons(self, W):
        xp, g, d = self.xp, self.gamma, self.dim
        rho, u, p = W[:, 0], W[:, 1:1 + d], W[:, -1]
        k = self.turb.k if self.turb is not None else 0.0
        E = p / (g - 1.0) + rho * (0.5 * xp.sum(u * u, axis=1) + k)
        return xp.concatenate([rho[:, None], rho[:, None] * u, E[:, None]], axis=1)

    # ------------------------------------------------------------------ boundaries
    def _build_boundaries(self):
        fv, xp, case, d = self.fv, self.xp, self.case, self.dim
        nb = fv.n_bf
        code = np.full(nb, WALL, dtype=np.int64)
        p0 = np.zeros(nb)
        T0 = np.zeros(nb)
        pb = np.zeros(nb)
        Tb = np.zeros(nb)
        mach = np.zeros(nb)
        dirv = np.zeros((nb, d))
        vel = np.zeros((nb, d))
        wallT = np.full(nb, np.nan)
        has_dir = np.zeros(nb, dtype=bool)
        self.zone_specs = {}
        for z in self.mesh.boundary_zones():
            spec = case.boundaries.get(z.name) or CompBC(kind=FLUENT_TO_COMP.get(z.type, "wall"))
            self.zone_specs[z.name] = spec
            m = fv.bzone == z.id
            if not m.any():
                continue
            code[m] = _CODES[spec.kind]
            if spec.kind == "wall" and not case.viscous:
                code[m] = SLIP
            p0[m], T0[m], pb[m], Tb[m], mach[m] = spec.p0, spec.T0, spec.p, spec.T, spec.mach
            if spec.direction is not None:
                v = np.asarray((list(spec.direction) + [0.0] * 3)[:d], dtype=float)
                dirv[m] = v / np.linalg.norm(v)
                has_dir[m] = True
            if spec.velocity is not None:
                vel[m] = (list(spec.velocity) + [0.0] * 3)[:d]
            if spec.wall_T is not None:
                wallT[m] = spec.wall_T
        n_h = self.be.to_numpy(self.n_b).astype(float)
        dirv[~has_dir] = -n_h[~has_dir]  # default inflow direction: normal into the domain
        a = lambda v: xp.asarray(v, dtype=self.dtype)  # noqa: E731
        self.bcode = xp.asarray(code)
        self.bc_p0, self.bc_T0, self.bc_p, self.bc_T, self.bc_mach = a(p0), a(T0), a(pb), a(Tb), a(mach)
        self.bc_dir, self.bc_vel = a(dirv), a(vel)
        self.bc_wallT = a(wallT)
        self.is_iso = xp.asarray(~np.isnan(wallT))

    def _ghost(self, WP):
        """Ghost (outer) primitive state on every boundary face from the inner state WP."""
        xp, g, R, d = self.xp, self.gamma, self.R, self.dim
        n = self.n_b
        code = self.bcode
        rho, u, p = WP[:, 0], WP[:, 1:1 + d], WP[:, -1]
        un = xp.sum(u * n, axis=1)
        c = xp.sqrt(g * p / rho)
        out = WP.copy()

        def put(mask, r, uu, pp):
            m = mask[:, None]
            new = xp.concatenate([r[:, None], uu, pp[:, None]], axis=1)
            return xp.where(m, new, out)

        # slip wall / symmetry / axis: mirror the normal velocity
        um = u - 2.0 * un[:, None] * n
        out = put(code == SLIP, rho, um, p)
        # no-slip wall: reflect the velocity with the cell's own density, so the HLLC contact speed is
        # exactly zero and no mass or convective enthalpy crosses the wall. (An isothermal ghost
        # density p / (R T_g) differs from rho, makes S_L != -S_R and pumps mass through the wall.)
        # The wall temperature enters through the face state and the viscous flux (_wall_face_state).
        out = put(code == WALL, rho, -u, p)
        # pressure outlet: static p when subsonic, extrapolate when supersonic; backflow at T (total)
        # with zero tangential velocity so entering characteristics do not amplify shear
        sup = un >= c
        back = un < 0
        p_o = xp.where(sup, p, self.bc_p)
        T_bf = xp.maximum(self.bc_T - 0.5 * un * un / self.case.gas.cp, 0.1 * self.bc_T)
        r_o = xp.where(back, p_o / (R * T_bf), rho * (p_o / p) ** (1.0 / g))  # isentropic to p_out
        u_o = xp.where(back[:, None], un[:, None] * n, u)
        out = put(code == P_OUT, r_o, u_o, p_o)
        # pressure inlet (subsonic): total enthalpy and entropy of the reservoir come in, the Riemann
        # invariant J = q - 2c/(gamma-1) of the wave running upstream comes out of the interior
        # (q = V cos(alpha): speed into the domain along the inward normal, cos(alpha) = -d_in . n).
        # Eliminating V = q / cos(alpha) from c0^2 = c^2 + (gamma-1)/2 V^2 gives a quadratic for c_in.
        c0sq = g * R * self.bc_T0
        J = -un - 2.0 * c / (g - 1.0)
        ca = xp.maximum(-xp.sum(self.bc_dir * n, axis=1), 1e-6)
        inv_ca2 = 1.0 / (ca * ca)
        qa = 1.0 + 2.0 * inv_ca2 / (g - 1.0)
        bq = 2.0 * J * inv_ca2
        cq = 0.5 * (g - 1.0) * J * J * inv_ca2 - c0sq
        disc = xp.maximum(bq * bq - 4.0 * qa * cq, 0.0)
        c_in = (-bq + xp.sqrt(disc)) / (2.0 * qa)
        # between stagnation (q = 0, c = c0) and sonic inflow; a supersonic inlet takes the given static p
        c_sonic = xp.sqrt(2.0 * c0sq / (g + 1.0))
        c_in = xp.clip(c_in, c_sonic, xp.sqrt(c0sq))
        T_in = c_in * c_in / (g * R)
        p_in = self.bc_p0 * (T_in / self.bc_T0) ** (g / (g - 1.0))
        M2 = 2.0 / (g - 1.0) * (self.bc_T0 / T_in - 1.0)
        sup_in = (c_in <= c_sonic) & (self.bc_p < p_in)
        p_in = xp.where(sup_in, self.bc_p, p_in)
        M2 = xp.where(sup_in, 2.0 / (g - 1.0) * ((self.bc_p0 / p_in) ** ((g - 1.0) / g) - 1.0), M2)
        T_in = self.bc_T0 / (1.0 + 0.5 * (g - 1.0) * M2)
        vmag = xp.sqrt(xp.maximum(M2, 0.0) * g * R * T_in)
        out = put(code == P_IN, p_in / (R * T_in), vmag[:, None] * self.bc_dir, p_in)
        # velocity inlet: u and T imposed, p from the interior
        out = put(code == V_IN, p / (R * self.bc_T), self.bc_vel, p)
        # supersonic inlet: everything imposed
        out = put(code == SUP_IN, self.bc_p / (R * self.bc_T), self.bc_vel, self.bc_p)
        # characteristic far field (Riemann invariants normal to the face)
        c_inf = xp.sqrt(g * R * self.bc_T)
        u_inf = (self.bc_mach * c_inf)[:, None] * self.bc_dir
        r_inf = self.bc_p / (R * self.bc_T)
        un_inf = xp.sum(u_inf * n, axis=1)
        Rp = un + 2.0 * c / (g - 1.0)
        Rm = un_inf - 2.0 * c_inf / (g - 1.0)
        un_b = 0.5 * (Rp + Rm)
        c_b = 0.25 * (g - 1.0) * (Rp - Rm)
        inflow = un_b < 0
        s_b = xp.where(inflow, self.bc_p / r_inf ** g, p / rho ** g)
        ut_b = xp.where(inflow[:, None], u_inf - un_inf[:, None] * n, u - un[:, None] * n)
        r_b = (xp.maximum(c_b, 1e-12) ** 2 / (g * s_b)) ** (1.0 / (g - 1.0))
        p_b = r_b * c_b ** 2 / g
        u_b = ut_b + un_b[:, None] * n
        supersonic = xp.abs(un_inf) >= c_inf
        r_ff = xp.where(supersonic, xp.where(un_inf < 0, r_inf, rho), r_b)
        p_ff = xp.where(supersonic, xp.where(un_inf < 0, self.bc_p, p), p_b)
        u_ff = xp.where(supersonic[:, None], xp.where((un_inf < 0)[:, None], u_inf, u), u_b)
        out = put(code == FARFIELD, r_ff, u_ff, p_ff)
        return out

    # ------------------------------------------------------------------ fluxes
    def _euler_flux(self, W, n):
        """Physical Euler flux F(W).n per unit area."""
        xp, g, d = self.xp, self.gamma, self.dim
        rho, u, p = W[:, 0], W[:, 1:1 + d], W[:, -1]
        un = xp.sum(u * n, axis=1)
        E = p / (g - 1.0) + 0.5 * rho * xp.sum(u * u, axis=1)
        return xp.concatenate([(rho * un)[:, None], rho[:, None] * u * un[:, None] + p[:, None] * n,
                               ((E + p) * un)[:, None]], axis=1)

    def _hllc(self, WL, WR, n, beta=None):
        """HLLC flux per unit area (Toro 2009, ch. 10) with Einfeldt / Roe wave-speed estimates.

        When ``self.low_mach`` is enabled, applies the Thornber, Mockett & Drikakis (2008)
        velocity-difference scaling z = sqrt(max(beta_L, beta_R)) while retaining the physical
        acoustic wave speeds SL, SR so S_L <= S_M <= S_R and positivity of star states hold."""
        xp, g, d = self.xp, self.gamma, self.dim
        tiny = float(np.finfo(WL.dtype).tiny)
        rL, uL, pL = WL[:, 0], WL[:, 1:1 + d], WL[:, -1]
        rR, uR, pR = WR[:, 0], WR[:, 1:1 + d], WR[:, -1]
        cL, cR = xp.sqrt(g * pL / rL), xp.sqrt(g * pR / rR)
        if self.low_mach:
            if beta is None:
                beta_L = xp.clip(xp.sum(uL**2, axis=1) / cL**2, 1e-5, 1.0)
                beta_R = xp.clip(xp.sum(uR**2, axis=1) / cR**2, 1e-5, 1.0)
            else:
                beta_L, beta_R = beta
            z = xp.sqrt(xp.clip(xp.maximum(beta_L, beta_R), 0.0, 1.0))[:, None]
            uL_eff = 0.5 * ((1.0 + z) * uL + (1.0 - z) * uR)
            uR_eff = 0.5 * ((1.0 + z) * uR + (1.0 - z) * uL)
            WL_eff = xp.concatenate([rL[:, None], uL_eff, pL[:, None]], axis=1)
            WR_eff = xp.concatenate([rR[:, None], uR_eff, pR[:, None]], axis=1)
            uL, uR = uL_eff, uR_eff
        else:
            WL_eff, WR_eff = WL, WR
        unL, unR = xp.sum(uL * n, axis=1), xp.sum(uR * n, axis=1)
        EL = pL / (g - 1.0) + 0.5 * rL * xp.sum(uL * uL, axis=1)
        ER = pR / (g - 1.0) + 0.5 * rR * xp.sum(uR * uR, axis=1)
        sl, sr = xp.sqrt(rL), xp.sqrt(rR)
        w = sl / (sl + sr)
        u_roe = w[:, None] * uL + (1.0 - w)[:, None] * uR
        H_roe = w * (EL + pL) / rL + (1.0 - w) * (ER + pR) / rR
        c_roe = xp.sqrt(xp.maximum((g - 1.0) * (H_roe - 0.5 * xp.sum(u_roe * u_roe, axis=1)), tiny))
        un_roe = xp.sum(u_roe * n, axis=1)
        SL = xp.minimum(unL - cL, un_roe - c_roe)
        SR = xp.maximum(unR + cR, un_roe + c_roe)
        den = rL * (SL - unL) - rR * (SR - unR)
        SM = (pR - pL + rL * unL * (SL - unL) - rR * unR * (SR - unR)) / xp.where(xp.abs(den) > tiny, den, 1.0)
        FL = self._euler_flux(WL_eff, n)
        FR = self._euler_flux(WR_eff, n)

        def star(r, u, p, un, E, S):
            dS = S - SM
            coef = r * (S - un) / xp.where(xp.abs(dS) > tiny, dS, 1.0)
            mom = coef[:, None] * (u + (SM - un)[:, None] * n)
            dSu = S - un
            ene = coef * (E / r + (SM - un) * (SM + p / (r * xp.where(xp.abs(dSu) > tiny, dSu, 1.0))))
            return xp.concatenate([coef[:, None], mom, ene[:, None]], axis=1)

        QL = xp.concatenate([rL[:, None], rL[:, None] * uL, EL[:, None]], axis=1)
        QR = xp.concatenate([rR[:, None], rR[:, None] * uR, ER[:, None]], axis=1)
        FsL = FL + SL[:, None] * (star(rL, uL, pL, unL, EL, SL) - QL)
        FsR = FR + SR[:, None] * (star(rR, uR, pR, unR, ER, SR) - QR)
        return xp.where((SL >= 0)[:, None], FL, xp.where((SM >= 0)[:, None], FsL,
                                                          xp.where((SR > 0)[:, None], FsR, FR)))

    def _pick_flux_kernel(self) -> str:
        """native C++/OpenMP (NumPy, FP64), CUDA (CuPy, FP64) or the vectorised array code."""
        if self.low_mach:
            return "array"
        if self.dtype != np.float64:
            return "array"
        from .. import native

        if self.xp is np:
            return "native-cpu" if native.available() else "array"
        from ..native import cuda

        return "native-cuda" if cuda.available() else "array"

    def _flux(self, WL, WR, n, A, beta=None):
        """HLLC flux times the face areas, on the fastest available kernel."""
        if self.flux_kernel == "native-cpu":
            from .. import native

            return native.hllc_flux(WL, WR, n, A, self.gamma)
        if self.flux_kernel == "native-cuda":
            from ..native import cuda

            return cuda.hllc_flux(WL, WR, n, A, self.gamma)
        return self._hllc(WL, WR, n, beta) * A[:, None]

    def _viscosity(self, T):
        g = self.case.gas
        if not g.sutherland:
            return g.mu + 0.0 * T
        return g.sutherland_mu_ref * (T / g.t_ref) ** 1.5 * (g.t_ref + g.s_const) / (T + g.s_const)

    # ------------------------------------------------------------------ residual
    def _face_state(self, WP_b, Wg):
        """Primitive state on the boundary faces: the mean of cell and ghost, except on no-slip walls,
        where u = 0, p = p_P and T is the prescribed wall temperature (isothermal) or T_P (adiabatic)."""
        xp = self.xp
        Wf = 0.5 * (WP_b + Wg)
        p = WP_b[:, -1]
        Tw = xp.where(self.is_iso, self.bc_wallT, p / (WP_b[:, 0] * self.R))
        Wf[:, 0] = xp.where(self.bcode == WALL, p / (self.R * Tw), Wf[:, 0])
        return Wf

    def _gradients(self, W, Wface_b):
        """Least-squares gradients (nc, nvar, dim) of the primitive variables."""
        xp = self.xp
        return xp.stack([self.fv.gradient(W[:, k], Wface_b[:, k]) for k in range(self.nvar)], axis=1)

    def _limiter(self, W, Wface_b, grad):
        xp, fv = self.xp, self.fv
        P, N, Pb = fv.P, fv.N, fv.Pb
        Wmax, Wmin = W.copy(), W.copy()
        for idx, other in ((P, W[N]), (N, W[P]), (Pb, Wface_b)):
            _scatter_max(xp, Wmax, idx, other)
            _scatter_min(xp, Wmin, idx, other)
        phi = xp.ones_like(W)
        tiny = float(np.finfo(W.dtype).tiny)  # 1e-300 is 0 in fp32 and turned 0/0 into NaN
        dW_range = xp.maximum(xp.max(Wmax, axis=0) - xp.min(Wmin, axis=0), math.sqrt(tiny))
        for cells, dx in ((P, fv.dP_f), (N, fv.dN_f), (Pb, fv.db)):
            d2 = xp.einsum("fkd,fd->fk", grad[cells], dx)
            d1 = xp.where(d2 > 0, Wmax[cells] - W[cells], Wmin[cells] - W[cells])
            if self.case.limiter == "barth":
                ph = xp.where(xp.abs(d2) > tiny, xp.minimum(1.0, d1 / xp.where(xp.abs(d2) > tiny, d2, 1.0)), 1.0)
            else:  # Venkatakrishnan, threshold scaled with the variable's global range
                eps2 = (self.case.venkat_k * self.h[cells] / self._L) ** 3
                eps2 = eps2[:, None] * dW_range[None, :] ** 2
                # common factor d2 cancelled analytically: no removable 0/0 at d2 = 0
                num = d1 ** 2 + eps2 + 2.0 * d2 * d1
                den = d1 ** 2 + 2.0 * d2 ** 2 + d1 * d2 + eps2
                ph = xp.where(den > 0, num / xp.where(den > 0, den, 1.0), 1.0)
            _scatter_min(xp, phi, cells, xp.clip(ph, 0.0, 1.0))
        return phi

    def residual(self, Q, *, audit=None):
        """Net outflow R(Q) per cell and equation (residual = rate of change x V with a minus sign)."""
        xp, fv = self.xp, self.fv
        W = self.prim(Q)
        P, N, Pb = fv.P, fv.N, fv.Pb
        WP_b = W[Pb]
        Wg = self._ghost(WP_b)
        Wface_b = self._face_state(WP_b, Wg)
        grad = None
        if self.case.order == 2 or self.case.viscous:
            grad = self._gradients(W, Wface_b)
        if self.case.order == 2:
            # Reconstruct and limit (T, u, p), not (rho, u, p). Limiting rho and p separately bounds
            # each of them by its neighbours but not their ratio: across a strong expansion a face
            # could take p near the largest and rho near the smallest neighbour value, a temperature
            # far above any cell's. Wall cells before a sharp nozzle throat settled 60 % above the
            # reservoir temperature that way. With T limited itself, the face enthalpy stays within
            # the neighbours' range.
            Rg = self.R
            V = W.copy()
            V[:, 0] = W[:, -1] / (W[:, 0] * Rg)
            Vb = Wface_b.copy()
            Vb[:, 0] = Wface_b[:, -1] / (Wface_b[:, 0] * Rg)
            gV = grad.copy()
            gV[:, 0, :] = (grad[:, -1, :] - (Rg * V[:, 0])[:, None] * grad[:, 0, :]) / (W[:, 0] * Rg)[:, None]
            phi = self._limiter(V, Vb, gV) if self.case.limiter != "none" else xp.ones_like(W)

            def to_w(X, fallback):
                bad = (X[:, 0] <= 0) | (X[:, -1] <= 0)
                out = X.copy()
                out[:, 0] = X[:, -1] / (Rg * xp.where(bad, 1.0, X[:, 0]))
                return xp.where(bad[:, None], fallback, out), bad

            WL, badL = to_w(V[P] + phi[P] * xp.einsum("fkd,fd->fk", gV[P], fv.dP_f), W[P])
            WR, badR = to_w(V[N] + phi[N] * xp.einsum("fkd,fd->fk", gV[N], fv.dN_f), W[N])
            bad = badL | badR  # one side unusable: both sides fall back to their cell values
            WL = xp.where(bad[:, None], W[P], WL)
            WR = xp.where(bad[:, None], W[N], WR)
            WbL, _ = to_w(V[Pb] + phi[Pb] * xp.einsum("fkd,fd->fk", gV[Pb], fv.db), WP_b)
            Wgb = self._ghost(WbL)
        else:
            WL, WR, WbL, Wgb = W[P], W[N], WP_b, Wg
        beta_i = beta_b = None
        if self.low_mach:
            beta = self._low_mach_beta(W)
            beta_i, beta_b = (beta[P], beta[N]), (beta[Pb], beta[Pb])
        F = self._flux(WL, WR, self.n_i, self.A_i, beta_i)
        Fb = self._flux(WbL, Wgb, self.n_b, self.A_b, beta_b)
        self.mdot_i, self.mdot_b, self.grad_last, self.W_last = F[:, 0], Fb[:, 0], grad, W
        if self.case.viscous:
            Fv, Fvb = self._viscous_fluxes(W, grad, Wface_b, WP_b, Wg)
            F = F - Fv * self.A_i[:, None]
            Fb = Fb - Fvb * self.A_b[:, None]
        if self.turb is not None:
            k = self.turb.k
            kb = self.turb._face_values(k, self.turb.k_in, 0.0)
            F[:, -1] += self.mdot_i * xp.where(self.mdot_i >= 0, k[P], k[N])
            Fb[:, -1] += self.mdot_b * xp.where(self.mdot_b >= 0, k[Pb], kb)
            # The gas HLLC flux uses thermodynamic pressure. Add the
            # isotropic turbulent traction and its work once, per face.
            p_t = (WL[:, 0] * k[P] + WR[:, 0] * k[N]) / 3.0
            p_tb = (2.0 / 3.0) * Wface_b[:, 0] * kb
            self._add_pressure_flux(F, p_t, WL, WR, self.n_i, self.A_i)
            self._add_pressure_flux(Fb, p_tb, WbL, Wgb, self.n_b, self.A_b)
            dk, dkb = self.turb.k_diffusion(W, kb)
            F[:, -1] -= dk
            # An adiabatic wall has zero total diffusive energy flux.
            Fb[:, -1] -= xp.where(self.turb.wall_b & ~self.is_iso, 0.0, dkb)
        R = fv.Cdiff_d @ F + fv.Cb_d @ Fb
        if self.case.axisymmetric:
            # pressure (and hoop stress) on the two wedge faces: a radial source per radian
            src = W[:, -1]
            if self.turb is not None:
                src = src + (2.0 / 3.0) * W[:, 0] * self.turb.k
            if self.case.viscous:
                T = W[:, -1] / (W[:, 0] * self.R)
                mu = self._viscosity(T) + (self.turb.mut if self.turb is not None else 0.0)
                r = xp.maximum(fv.xc[:, 1], 1e-30)
                div = grad[:, 1, 0] + grad[:, 2, 1] + W[:, 2] / r
                src = src - 2.0 * mu * (W[:, 2] / r - div / 3.0)
            R[:, 2] = R[:, 2] - src * self.vol_planar
        if audit is not None:
            for name, col in (("mass", 0), ("energy", -1)):
                boundary = xp.sum(Fb[:, col], dtype=xp.float64)
                defect = xp.sum(R[:, col], dtype=xp.float64) - boundary
                scale = xp.sum(xp.abs(Fb[:, col]), dtype=xp.float64) + 2 * xp.sum(xp.abs(F[:, col]), dtype=xp.float64)
                tol = 64 * np.finfo(R.dtype).eps * float(scale)
                value = float(defect)
                audit[name] = {"boundary_outflow": float(boundary), "assembly_defect": value,
                               "tolerance": tol, "passed": bool(np.isfinite(value) and abs(value) <= tol)}
        return R, W

    def conservation_certificate(self):
        """Audit the semi-discrete mass and total-energy equations at the current state."""
        report = {}
        self.residual(self.Q, audit=report)
        return report

    def _add_pressure_flux(self, flux, pressure, left, right, normal, area):
        traction = (pressure * area)[:, None] * normal
        flux[:, 1:-1] += traction
        flux[:, -1] += 0.5 * self.xp.sum(traction * (left[:, 1:-1] + right[:, 1:-1]), axis=1)

    def _viscous_fluxes(self, W, grad, Wface_b, WP_b, Wg):
        """Viscous flux tau.n and energy flux (tau.u + k grad T).n per unit area."""
        xp, fv, d = self.xp, self.fv, self.dim
        R = self.R
        P, N, Pb = fv.P, fv.N, fv.Pb
        T = W[:, -1] / (W[:, 0] * R)
        gT = (grad[:, -1, :] - (R * T)[:, None] * grad[:, 0, :]) / (W[:, 0] * R)[:, None]
        gu = grad[:, 1:1 + d, :]  # (nc, d, d): gu[c, i, j] = d u_i / d x_j

        def face_grad(gc_P, gc_N, phiP, phiN, dvec, dlen2):
            gavg = 0.5 * (gc_P + gc_N)
            corr = (phiN - phiP - xp.sum(gavg * dvec, axis=-1)) / dlen2
            return gavg + corr[..., None] * dvec

        dl2 = xp.sum(fv.d * fv.d, axis=1)
        gu_f = face_grad(gu[P], gu[N], W[P, 1:1 + d], W[N, 1:1 + d], fv.d[:, None, :], dl2[:, None])
        gT_f = face_grad(gT[P], gT[N], T[P], T[N], fv.d, dl2)
        u_f = 0.5 * (W[P, 1:1 + d] + W[N, 1:1 + d])
        T_f = 0.5 * (T[P] + T[N])
        r_f = fv.xf[:, 1] if self.case.axisymmetric else None
        mut = self.turb.mut if self.turb is not None else None
        if self.case.turbulence == "smagorinsky":
            mut = self._smagorinsky(W, gu)
        mut_f = None if mut is None else 0.5 * (mut[P] + mut[N])
        Fv = self._tau_flux(gu_f, gT_f, u_f, T_f, self.n_i, r_f, mut_f)
        # boundary faces: correct strictly along n_b so skewed faces do not pollute tangential
        # wall derivatives while keeping grad_b . db = phi_fb - phi_P exact
        Tb_g = Wg[:, -1] / (Wg[:, 0] * R)
        Tf_b = xp.where(self.bcode == WALL, Wface_b[:, -1] / (Wface_b[:, 0] * R), 0.5 * (T[Pb] + Tb_g))
        uf_b = 0.5 * (WP_b[:, 1:1 + d] + Wg[:, 1:1 + d])
        gu_b = gu[Pb] + ((uf_b - W[Pb, 1:1 + d] - xp.sum(gu[Pb] * fv.db[:, None, :], axis=-1)) / self.db_len[:, None])[..., None] \
            * self.n_b[:, None, :]
        gT_b = gT[Pb] + ((Tf_b - T[Pb] - xp.sum(gT[Pb] * fv.db, axis=1)) / self.db_len)[:, None] * self.n_b
        adiabatic = (self.bcode == WALL) & ~self.is_iso
        gT_b = xp.where(adiabatic[:, None], gT_b - xp.sum(gT_b * self.n_b, axis=1)[:, None] * self.n_b, gT_b)
        noflux = (self.bcode == FARFIELD) | (self.bcode == P_OUT)
        slip = self.bcode == SLIP
        rb = fv.xfb[:, 1] if self.case.axisymmetric else None
        mut_b = None if mut is None else xp.where(self.bcode == WALL, 0.0, mut[Pb])
        Fvb = self._tau_flux(gu_b, gT_b, uf_b, Tf_b, self.n_b, rb, mut_b)
        # symmetry / slip-wall: zero tangential shear, zero viscous work, zero heat flux,
        # but retain normal viscous stress tau_nn n_b for exact Navier-Stokes reflection symmetry
        tn_slip = xp.sum(Fvb[:, 1:1 + d] * self.n_b, axis=1)[:, None] * self.n_b
        zero_col = xp.zeros((Fvb.shape[0], 1), dtype=Fvb.dtype)
        Fvb_slip = xp.concatenate([zero_col, tn_slip, zero_col], axis=1)
        Fvb = xp.where(slip[:, None], Fvb_slip, Fvb)
        Fvb = xp.where(noflux[:, None], 0.0 * Fvb, Fvb)
        return Fv, Fvb

    def _smagorinsky(self, W, gu=None):
        xp = self.xp
        if gu is None:
            interior = W[self.fv.Pb]
            gu = self._gradients(W, self._face_state(interior, self._ghost(interior)))[:, 1:-1, :]
        strain = 0.5 * (gu + gu.swapaxes(1, 2))
        div = xp.einsum("cii->c", gu)
        s2_dev = xp.maximum(2.0 * (strain**2).sum(axis=(1, 2)) - (2.0 / 3.0) * div * div, 0.0)
        return W[:, 0] * (0.17 * self.fv.vol ** (1.0 / 3.0)) ** 2 * xp.sqrt(s2_dev)

    def _tau_flux(self, gu, gT, u, T, n, r=None, mut=None):
        xp, d = self.xp, self.dim
        mu = self._viscosity(T)
        k = mu * self.case.gas.cp / self.case.gas.prandtl
        if mut is not None:
            pr_t = self.turb.prandtl_t if self.turb is not None else 0.9
            k = k + mut * self.case.gas.cp / pr_t
            mu = mu + mut
        div = xp.einsum("fii->f", gu)
        if r is not None:  # axisymmetric: + v / r
            div = div + xp.where(r > 1e-30, u[:, 1] / xp.where(r > 1e-30, r, 1.0), gu[:, 1, 1])
        tau = mu[:, None, None] * (gu + xp.swapaxes(gu, 1, 2))
        idx = xp.arange(d)
        tau[:, idx, idx] -= (2.0 / 3.0) * (mu * div)[:, None]
        tn = xp.einsum("fij,fj->fi", tau, n)
        en = xp.sum(tn * u, axis=1) + k * xp.sum(gT * n, axis=1)
        zero = xp.zeros_like(en)
        return xp.concatenate([zero[:, None], tn, en[:, None]], axis=1)

    # ------------------------------------------------------------------ time step
    def _low_mach_beta(self, W):
        xp = self.xp
        rho, p = W[:, 0], W[:, -1]
        speed2 = xp.sum(W[:, 1:-1]**2, axis=1)
        mu_eff = 0.0
        if self.case.viscous:
            mu_eff = self._viscosity(p / (rho * self.R))
            if self.turb is not None:
                mu_eff = mu_eff + self.turb.mut
                p = p + (2.0 / 3.0) * rho * self.turb.k
            if self.case.turbulence == "smagorinsky":
                mu_eff = mu_eff + self._smagorinsky(W)
        sound2 = self.gamma * p / rho
        beta = self.preconditioner.reference_beta(xp, speed2, sound2, rho, mu_eff, self.h, xp.sqrt(xp.max(speed2)))
        if self._dual_dt is not None and self._dual_dt > 0:
            # Venkateswaran-Merkle unsteady cutoff: beta_u >= (h / (c dt))^2 so acoustic
            # time steps recover unpreconditioned behavior while convective steps stay O(M^2).
            unsteady = (self.h / self._dual_dt) ** 2 / sound2
            beta = xp.minimum(1.0, xp.maximum(beta, unsteady))
        return beta

    def _spectral(self, W):
        """Face spectral radii (|u.n| + c) A (+ viscous part) on interior and boundary faces."""
        xp, fv, g, d = self.xp, self.fv, self.gamma, self.dim
        P, N, Pb = fv.P, fv.N, fv.Pb
        c = xp.sqrt(g * W[:, -1] / W[:, 0])
        un_P = xp.abs(xp.sum(W[P, 1:1 + d] * self.n_i, axis=1))
        un_N = xp.abs(xp.sum(W[N, 1:1 + d] * self.n_i, axis=1))
        if self.low_mach:
            vel = xp.sqrt(xp.sum(W[:, 1:1 + d] ** 2, axis=1))
            beta = self._low_mach_beta(W)
            eff_c = 0.5 * xp.sqrt(((1.0 - beta) * vel) ** 2 + 4.0 * beta * c**2)
        else:
            eff_c = c
        lam = xp.maximum(un_P + eff_c[P], un_N + eff_c[N]) * self.A_i
        lamb = (xp.abs(xp.sum(W[Pb, 1:1 + d] * self.n_b, axis=1)) + eff_c[Pb]) * self.A_b
        if self.case.viscous:
            T = W[:, -1] / (W[:, 0] * self.R)
            mu = self._viscosity(T) + (self.turb.mut if self.turb is not None else 0.0)
            if self.case.turbulence == "smagorinsky":
                mu = mu + self._smagorinsky(W)
            nu = mu / W[:, 0] * max(4.0 / 3.0, g / self.case.gas.prandtl)
            lam = lam + 2.0 * xp.maximum(nu[P], nu[N]) * self.A_i / self.d_len
            lamb = lamb + 2.0 * nu[Pb] * self.A_b / self.db_len
        return lam, lamb

    def _local_dt(self, W, cfl):
        fv = self.fv
        lam, lamb = self._spectral(W)
        Lc = fv.Cown_d @ lam + fv.Cnei_d @ lam + fv.Cb_d @ lamb
        return cfl * self.V / Lc, lam, lamb, Lc

    # ------------------------------------------------------------------ iteration
    @property
    def _L(self):
        if not hasattr(self, "_Lref"):
            lo, hi = self.mesh.bounding_box()
            self._Lref = float(np.linalg.norm(np.asarray(hi) - np.asarray(lo))) or 1.0
        return self._Lref

    def _positive(self, Q, dQ):
        """Largest relaxation in (0, 1] keeping rho and p positive (scaled update)."""
        xp = self.xp
        Qn = Q + dQ
        Wn = self.prim(Qn)
        ok = (Wn[:, 0] > 0) & (Wn[:, -1] > 0)
        if bool(xp.all(ok)):
            return dQ
        for a in (0.5, 0.25, 0.1, 0.03):
            Wn = self.prim(Q + a * dQ)
            okc = (Wn[:, 0] > 0) & (Wn[:, -1] > 0)
            dQ = xp.where(ok[:, None], dQ, a * dQ)
            ok = ok | okc
            if bool(xp.all(ok)):
                return dQ
        return xp.where(ok[:, None], dQ, 0.0 * dQ)

    def step(self) -> None:
        if self.finished:
            return
        c = self.case
        t0 = time.perf_counter()
        time_old = self.time
        if c.time == "transient":
            if self.low_mach:
                self._step_dual_time()
            else:
                self._step_rk3(global_dt=True)
        elif c.time == "steady-explicit":
            self._step_rk3(global_dt=False)
        else:
            self._step_implicit()
        if self.turb is not None:
            W = self.prim(self.Q)
            dt, _, _, _ = self._local_dt(W, self.cfl)
            if c.time == "transient":
                dt = self.xp.full(self.nc, self.time - time_old, dtype=self.dtype)
            k_max = self.turb.k + (1.0 - 1e-6) * W[:, -1] / ((self.gamma - 1.0) * W[:, 0])
            self._last_turb = self.turb.update(self.W_last, self.grad_last, dt, k_max)
        self.timers["iteration"] += time.perf_counter() - t0
        self.iteration += 1

    def _step_rk3(self, global_dt: bool):
        xp, c = self.xp, self.case
        Q0 = self.Q
        W = self.prim(Q0)
        dt, _, _, _ = self._local_dt(W, c.cfl)
        if global_dt:
            dtg = float(xp.min(dt)) if c.dt is None else float(c.dt)
            dtg = min(dtg, c.t_end - self.time) if c.t_end else dtg
            dt = xp.full(self.nc, dtg, dtype=self.dtype)
        precond = (not global_dt) and self.low_mach
        k = self.turb.k if self.turb is not None else None

        def stage_rhs(Qs, Rs, Ws):
            if precond:
                return self.preconditioner.precondition_residual(Qs, Rs, self._low_mach_beta(Ws), xp=xp, k=k)
            return Rs

        R, W0 = self.residual(Q0)
        self._record(R)
        R0 = stage_rhs(Q0, R, W0)
        Q1 = Q0 + self._positive(Q0, -R0 * (dt / self.V)[:, None])
        R1, W1 = self.residual(Q1)
        R1 = stage_rhs(Q1, R1, W1)
        Q2 = Q0 + self._positive(Q0, 0.25 * (Q1 - Q0 - R1 * (dt / self.V)[:, None]))
        R2, W2 = self.residual(Q2)
        R2 = stage_rhs(Q2, R2, W2)
        self.Q = Q0 + self._positive(Q0, (2.0 / 3.0) * (Q2 - Q0 - R2 * (dt / self.V)[:, None]))
        if global_dt:
            self.time += float(dt[0])

    def _step_dual_time(self):
        """Implicit Euler in physical time, Weiss-Smith in pseudo-time."""
        xp, c = self.xp, self.case
        old = self.Q
        prev_dual_dt = self._dual_dt
        W = self.prim(old)
        dt_limit, _, _, spectral = self._local_dt(W, c.cfl)
        dt = float(xp.min(dt_limit)) if c.dt is None else float(c.dt)
        dt = min(dt, c.t_end - self.time) if c.t_end else dt
        self._dual_dt = dt
        try:
            residual, W = self.residual(old)
            physical_diagonal = self.V / dt
            reference = xp.max(xp.abs(residual), axis=0)
            state_scale = xp.abs(old)
            acoustic_momentum = xp.sqrt(self.gamma * W[:, 0] * W[:, -1])
            state_scale[:, 1:-1] = xp.maximum(state_scale[:, 1:-1], acoustic_momentum[:, None])
            roundoff = 8.0 * np.finfo(self.dtype).eps * xp.max((physical_diagonal + spectral)[:, None] * state_scale, axis=0)
            target = c.dual_time_tol * reference + roundoff
            for iteration in range(c.dual_time_iterations + 1):
                rhs = residual + physical_diagonal[:, None] * (self.Q - old)
                if bool(xp.all(xp.max(xp.abs(rhs), axis=0) <= target)):
                    break
                if iteration == c.dual_time_iterations:
                    raise RuntimeError(f"dual-time residual did not reach tolerance in {iteration} iterations "
                                       f"at t={self.time + dt:g}, dt={dt:g}")
                self._implicit_update(rhs, W, physical_diagonal)
                residual, W = self.residual(self.Q)
        except Exception:
            self.Q = old
            self._dual_dt = prev_dual_dt
            self.residual(old)
            raise
        self._record(residual)
        self.time += dt

    def _step_implicit(self):
        """Implicit Euler, first-order Rusanov Jacobian, Jacobi sweeps (matrix-free)."""
        c = self.case
        R, W = self.residual(self.Q)
        rmax = self._record(R)
        # CFL ramp: grow while the residual falls, back off when it rises
        if rmax < self._prev_rmax:
            self.cfl = min(c.cfl_max, self.cfl * c.cfl_growth)
        elif rmax > 1.5 * self._prev_rmax:
            self.cfl = max(c.cfl, 0.5 * self.cfl)
        self._prev_rmax = rmax
        self._implicit_update(R, W)

    def _implicit_update(self, R, W, physical_diagonal=None):
        fv, c = self.fv, self.case
        P, N = fv.P, fv.N
        Q = self.Q
        dt, lam, _, Lc = self._local_dt(W, self.cfl)
        pseudo_diagonal = self.V / dt
        beta = self._low_mach_beta(W) if self.low_mach else None
        # Preconditioned Rusanov carries P(beta)^{-1} on both the pseudo-time derivative and
        # the artificial dissipation: M_diag = P_tau P(beta)^{-1} + Phi I, where P_tau = V/dtau + 0.5 Lc.
        P_tau = pseudo_diagonal + 0.5 * Lc
        D = P_tau if physical_diagonal is None else P_tau + physical_diagonal
        axi = c.axisymmetric
        if axi:
            # The radius-weighted face areas of a cell do not sum to zero: sum_f n_y A_f = planar area.
            # The cell's own state therefore enters its residual through 0.5 F_y(Q) and through the
            # pressure source, both times the planar area. Left out of the implicit operator (as for a
            # planar cell, where they cancel) the update diverged above CFL ~ 10; they are carried in
            # the sweeps below, and the diagonal is raised by their spectral bound.
            xp = self.xp
            ey = xp.zeros((1, self.dim), dtype=self.dtype)
            ey[0, 1] = 1.0
            vp = self.vol_planar[:, None]
            FY0 = self._euler_flux(W, ey)
            p0c = W[:, -1]
            cs = xp.sqrt(self.gamma * W[:, -1] / W[:, 0])
            axi_bound = (xp.sqrt(xp.sum(W[:, 1:1 + self.dim] ** 2, axis=1)) + cs) * self.vol_planar
            P_tau = P_tau + axi_bound
            D = D + axi_bound
        k = self.turb.k if self.turb is not None else None
        if beta is not None:
            if physical_diagonal is None:
                diagonal_beta = beta
                diss_beta = None  # P(beta) * P(beta)^{-1} = I
            else:
                # (P_tau P(beta)^{-1} + Phi I)^{-1} = (1 / D) P(diagonal_beta), and
                # P(diagonal_beta) * P(beta)^{-1} = P(diss_beta).
                denom_b = P_tau + beta * physical_diagonal
                diagonal_beta = beta * D / denom_b
                diss_beta = D / denom_b
            dQ = -self.preconditioner.precondition_residual(Q, R, diagonal_beta, xp=self.xp, k=k) / D[:, None]
        else:
            dQ = -R / D[:, None]
        n = self.n_i
        A = self.A_i[:, None]
        WP, WN = W[P], W[N]
        FP0, FN0 = self._euler_flux(WP, n), self._euler_flux(WN, n)
        lamA = lam[:, None]
        for _ in range(c.jacobi_sweeps):
            dQP, dQN = dQ[P], dQ[N]
            WPn = self.prim(Q[P] + dQP, None if k is None else k[P])
            WNn = self.prim(Q[N] + dQN, None if k is None else k[N])
            dFN = self._euler_flux(WNn, n) - FN0
            dFP = self._euler_flux(WPn, n) - FP0
            rhs_phys = -R - fv.Cown_d @ (0.5 * dFN * A) - fv.Cnei_d @ (-0.5 * dFP * A)
            rhs_diss = fv.Cown_d @ (0.5 * lamA * dQN) + fv.Cnei_d @ (0.5 * lamA * dQP)
            if axi:
                Wn = self.prim(Q + dQ)
                own = 0.5 * (self._euler_flux(Wn, ey) - FY0) * vp
                own[:, 2] -= (Wn[:, -1] - p0c) * self.vol_planar
                rhs_phys = rhs_phys - own
            if beta is not None:
                rhs = self.preconditioner.precondition_residual(Q, rhs_phys, diagonal_beta, xp=self.xp, k=k)
                if diss_beta is not None:
                    rhs = rhs + self.preconditioner.precondition_residual(Q, rhs_diss, diss_beta, xp=self.xp, k=k)
                else:
                    rhs = rhs + rhs_diss
            else:
                rhs = rhs_phys + rhs_diss
            dQ = rhs / D[:, None]
        self.Q = Q + self._positive(Q, dQ)

    def _record(self, R) -> float:
        """Scaled residuals: RMS per equation, divided by its largest value over the first 5 iterations.

        The momentum components share one scale (the largest of them): a component that starts at
        round-off level, such as w in a quasi-2-D 3-D case, would otherwise never fall below 1."""
        xp = self.xp
        rms = xp.sqrt(xp.mean(R * R, axis=0))
        names = ["continuity"] + ["x-momentum", "y-momentum", "z-momentum"][:self.dim] + ["energy"]
        vals = [float(v) for v in self.be.to_numpy(rms)]
        if self.iteration < 5 or not self._res0:
            for nm, v in zip(names, vals):
                self._res0[nm] = max(self._res0.get(nm, 0.0), v, 1e-300)
            mom = max(self._res0[nm] for nm in names[1:-1])
            for nm in names[1:-1]:
                self._res0[nm] = mom
        res = {nm: v / self._res0[nm] for nm, v in zip(names, vals)}
        self._last_res = res
        rmax = max(res.values())
        if not math.isfinite(rmax):
            raise FloatingPointError("compressible solver diverged (non-finite residual)")
        if self.case.time != "transient" and self.iteration > 5 and rmax < self.case.tol:
            self.converged = True
        return rmax

    # ------------------------------------------------------------------ reporting
    @property
    def finished(self) -> bool:
        c = self.case
        if c.time == "transient":
            return self.time >= c.t_end * (1 - 1e-12) or self.iteration >= c.max_iter
        return self.converged or self.iteration >= c.max_iter

    @property
    def step_count(self) -> int:
        return self.iteration

    @property
    def t(self):
        return self.time if self.case.time == "transient" else self.iteration

    def residuals(self) -> dict:
        r = dict(self._last_res)
        r.update(getattr(self, "_last_turb", {}))
        return {"raw": r, "scaled": r, "normalized": r}

    def fields(self, names=None) -> Dict[str, np.ndarray]:
        h = self.be.to_numpy
        W = h(self.prim(self.Q)).astype(np.float64)
        d, g, R = self.dim, self.gamma, self.R
        out = {"density": W[:, 0], "x-velocity": W[:, 1], "y-velocity": W[:, 2]}
        if d == 3:
            out["z-velocity"] = W[:, 3]
        out["pressure"] = W[:, -1]
        out["temperature"] = W[:, -1] / (W[:, 0] * R)
        vm = np.linalg.norm(W[:, 1:1 + d], axis=1)
        out["velocity-magnitude"] = vm
        out["mach-number"] = vm / np.sqrt(g * W[:, -1] / W[:, 0])
        if self.turb is not None:
            out.update(self.turb.fields())
        if names:
            out = {k: v for k, v in out.items() if k in names}
        return {k: self.fv.to_original(v) for k, v in out.items()}

    def cell_centres(self) -> np.ndarray:
        return self.fv.to_original(self.fv.geometry.cell_centre)

    def mass_balance(self) -> dict:
        """Mass flow out of every boundary zone (kg/s per radian in axisymmetric cases).

        Uses the discrete boundary fluxes of the residual itself (second-order reconstruction and
        low-Mach scaling included), so a converged run balances to round-off."""
        fv = self.fv
        self.residual(self.Q)
        Fh = self.be.to_numpy(self.mdot_b)
        out = {}
        for z in self.mesh.boundary_zones():
            m = fv.bzone == z.id
            if m.any():
                out[z.name] = float(Fh[m].sum())
        return out

    def describe(self) -> dict:
        c = self.case
        return {"solver": "density-based " + ("Navier-Stokes" if c.viscous else "Euler")
                + (" + Smagorinsky LES" if c.turbulence == "smagorinsky" else " + k-omega SST" if self.turb is not None else "")
                + (" axisymmetric" if c.axisymmetric else ""), "flux": "HLLC",
                "flux_kernel": self.flux_kernel, "order": c.order, "limiter": c.limiter, "time": c.time, "backend": self.be.name,
                "device": self.be.device, "precision": str(self.dtype), "cells": self.nc, "dim": self.dim,
                "setup_seconds": round(self.setup_seconds, 3)}
