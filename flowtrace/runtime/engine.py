"""Simulation jobs: plan -> (FMG) -> iterate -> monitor -> validate -> export.

A :class:`Job` runs in its own thread and publishes JSON-able events
(status, plan, residuals, frames, log lines, results) to an :class:`EventHub`
that any number of listeners (the web UI over Server-Sent Events, the CLI)
can subscribe to. The solver thread never waits for listeners: frames are
throttled by wall-clock time and downsampled before leaving the device.
"""

from __future__ import annotations

import base64
import os
import queue
import threading
import time
import traceback
import uuid
from collections import deque
from typing import Optional

import numpy as np

from ..hardware.backend import get_backend
from .checkpoint import CheckpointWriter


class EventHub:
    def __init__(self, history: int = 4000):
        self._subs = set()
        self._lock = threading.Lock()
        self.residuals = deque(maxlen=history)
        self.log = deque(maxlen=500)
        self.latest = {}

    def subscribe(self) -> "queue.Queue":
        q: "queue.Queue" = queue.Queue(maxsize=256)
        with self._lock:
            self._subs.add(q)
        return q

    def unsubscribe(self, q) -> None:
        with self._lock:
            self._subs.discard(q)

    def publish(self, event: dict) -> None:
        typ = event.get("type")
        if typ == "residuals":
            self.residuals.append(event)
        elif typ == "log":
            self.log.append(event)
        else:
            self.latest[typ] = event
        with self._lock:
            subs = list(self._subs)
        for q in subs:
            try:
                q.put_nowait(event)
            except queue.Full:
                # slow listener: drop its oldest event rather than stall the solver
                try:
                    q.get_nowait()
                    q.put_nowait(event)
                except queue.Empty:
                    pass

    def snapshot(self) -> dict:
        return {"residuals": list(self.residuals), "log": list(self.log), "latest": dict(self.latest)}


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.float32).tobytes()).decode("ascii")


def _display_range(field: str, a: np.ndarray):
    """Colour range robust to isolated spikes (e.g. vorticity at staircase corners)."""
    v = a[np.isfinite(a)]
    if v.size == 0:
        return 0.0, 1.0
    if field == "vorticity":
        m = float(np.percentile(np.abs(v), 99.0)) or float(np.abs(v).max()) or 1.0
        return -m, m
    lo, hi = np.percentile(v, [0.1, 99.9]) if v.size > 1000 else (v.min(), v.max())
    if hi <= lo:
        lo, hi = float(v.min()), float(v.max()) + 1e-30
    return float(lo), float(hi)


def _downsample(a: np.ndarray, max_n: int) -> np.ndarray:
    """Block-average a 2-D (nx, ny) array so that both sides are <= max_n (NaN aware)."""
    fx = max(1, int(np.ceil(a.shape[0] / max_n)))
    fy = max(1, int(np.ceil(a.shape[1] / max_n)))
    if fx == 1 and fy == 1:
        return a
    nx, ny = a.shape[0] // fx * fx, a.shape[1] // fy * fy
    b = a[:nx, :ny].reshape(nx // fx, fx, ny // fy, fy)
    with np.errstate(invalid="ignore"):
        cnt = np.sum(np.isfinite(b), axis=(1, 3))
        s = np.nansum(b, axis=(1, 3))
        return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)


class Job:
    """One simulation run. ``spec`` is the JSON request coming from the UI/CLI."""

    def __init__(self, spec: dict, hub: EventHub, workdir: str, meshes: Optional[dict] = None):
        self.id = uuid.uuid4().hex[:8]
        self.spec = spec
        self.hub = hub
        self.workdir = workdir
        self.meshes = meshes or {}
        self.kind = spec.get("kind", "structured")
        self.status = "created"
        self.error = None
        self.exception: Optional[BaseException] = None
        self.solver = None
        self.plan = None
        self.result = {}
        self.view_field = spec.get("field")
        self.max_performance = spec.get("max_performance") is True
        self.frame_interval = float(spec.get("frame_interval", 0.125 if self.max_performance else 0.25))
        self.max_frame = int(spec.get("max_frame", 384))
        self._stop = threading.Event()
        self._thread = None
        self.started = None
        self.finished_at = None
        self.probe_log = {"t": [], "v": [], "u": []}
        self.mesh = None

    # ------------------------------------------------------------------
    def log(self, msg: str, level: str = "info"):
        self.hub.publish({"type": "log", "level": level, "msg": msg, "t": time.time(), "job": self.id})

    def progress(self, fraction: float, label: str = ""):
        """Planning progress (0..1) for the dashboard's loading screen."""
        self.hub.publish({"type": "progress", "job": self.id, "fraction": max(0.0, min(1.0, float(fraction))),
                          "label": label})

    def set_status(self, status: str, **extra):
        self.status = status
        self.hub.publish({"type": "status", "status": status, "job": self.id, "kind": self.kind, **extra})

    def start(self):
        self._thread = threading.Thread(target=self._run, name=f"flowtrace-job-{self.id}", daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()

    def join(self, timeout=None):
        if self._thread:
            self._thread.join(timeout)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    # ------------------------------------------------------------------
    def _run(self):
        self.started = time.time()
        previous_threads = None
        try:
            if self.max_performance:
                self.log("Max Performance: sustained CPU load can make other apps slow or briefly unresponsive.", "warn")
                from .. import native
                from ..structured import kernels

                native.set_threads(native.max_threads())
                if kernels.HAVE_NUMBA:
                    import numba

                    previous_threads = numba.get_num_threads()
                    numba.set_num_threads(numba.config.NUMBA_NUM_THREADS)
                    self.log(f"Max Performance: up to {numba.get_num_threads()} Numba threads in parallel kernels.")
            if self.kind == "structured":
                self._run_structured()
            else:
                self._run_unstructured()
        except Exception as exc:
            self.error = f"{type(exc).__name__}: {exc}"
            self.exception = exc
            # what the user asked for (a file, zone, backend, memory) or a diverged run: one line;
            # anything else is a fault and keeps its traceback (FLOWTRACE_DEBUG=1: always)
            expected = is_input_error(exc) or isinstance(exc, FloatingPointError)
            self.log(self.error if expected and not os.environ.get("FLOWTRACE_DEBUG") else traceback.format_exc(),
                     "error")
            self.set_status("error", error=self.error)
        finally:
            if previous_threads is not None:
                numba.set_num_threads(previous_threads)
            self.finished_at = time.time()

    # ---------------- structured (MAC) ----------------
    def _structured_case(self):
        from ..structured.case import StructuredCase, make_preset

        spec = self.spec
        if spec.get("preset"):
            case = make_preset(spec["preset"], **spec.get("params", {}))
        else:
            case = StructuredCase.from_dict(spec["case"])
        for k, v in (spec.get("overrides") or {}).items():
            if not hasattr(case, k):
                raise ValueError(f"unknown case field {k!r}")
            setattr(case, k, v)
        return case

    def _run_structured(self):
        from ..hardware.planner import plan_structured
        from ..structured.sequencing import coarse_case, prolong
        from ..structured.solver import MACSolver

        case = self._structured_case()
        if (self.max_performance and self.spec.get("mode") != "steady-simplec" and case.poisson == "auto"
                and case.obstacles and case.left.kind != "periodic" and case.bottom.kind != "periodic"
                and case.cells <= 65_536):
            case.poisson = "direct"
        self.case = case
        self.set_status("planning", name=case.name)
        self.progress(0.05, "Reading the case")
        self.log(f"Case: {case.name}  grid {case.nx}x{case.ny}  ({case.cells:,} cells)")
        if self.spec.get("mode") == "steady-simplec":
            return self._run_structured_as_simplec(case)
        self.progress(0.15, "Measuring the hardware")
        plan, solver = plan_structured(case, autotune=self.spec.get("autotune", True))
        self.progress(1.0, "Ready")
        self.plan = plan.to_dict()
        self.hub.publish({"type": "plan", "plan": self.plan, "describe": solver.describe()})
        for p in plan.placements:
            self.log(f"[plan] {p.stage}: {p.device} | {p.method} - {p.reason}")
        for n in plan.notes:
            self.log(f"[plan] {n}")
        use_fmg = self.spec.get("fmg", True) and plan.fmg
        if use_fmg:
            prev = None
            for f in plan.fmg:
                cc = coarse_case(case, f)
                cs = MACSolver(cc, backend=solver.be, dtype=solver.dtype)
                if prev is not None:
                    prolong(prev, cs)
                self.log(f"[FMG] level 1/{f}: {cc.nx}x{cc.ny}")
                self._loop(cs, label=f"FMG 1/{f}", publish_frames=True)
                if self._stop.is_set():
                    break
                prev = cs
            if prev is not None and not self._stop.is_set():
                prolong(prev, solver)
                solver.step_count = 0
                self.log("[FMG] prolongated to the fine grid")
        self.solver = solver
        if not self._stop.is_set():
            self._loop(solver, label="fine")
        self._finish_structured(solver)

    def _run_structured_as_simplec(self, case):
        from ..fluent.convert import structured_boundary_specs, structured_mesh
        from ..structured.solver import MACSolver
        from ..unstructured.case import UnstructuredCase

        probe = MACSolver(case, backend=get_backend("numpy"))  # masks only, cheap
        mesh = structured_mesh(case, probe.solid_h)
        ucase = UnstructuredCase(
            name=case.name + " (SIMPLEC)", boundaries=structured_boundary_specs(case),
            density=1.0, viscosity=case.nu, energy=case.energy, conductivity=case.kappa, cp=1.0,
            buoyancy=list(case.buoyancy) + [0.0], t_ref=case.t_ref, max_iter=int(self.spec.get("max_iter", 5000)),
            tol=float(self.spec.get("tol", 1e-5)), backend=self.spec.get("backend", "auto"),
            init_T=case.init_T, turbulence=self.spec.get("turbulence", "laminar"),
            turb_intensity=float(self.spec.get("turb_intensity", 0.05)),
            turb_viscosity_ratio=float(self.spec.get("turb_viscosity_ratio", 10.0)),
        )
        self.mesh = mesh
        self._run_unstructured(mesh=mesh, ucase=ucase)

    def _finish_structured(self, solver):
        from ..validation.checks import validate_structured

        res = {"steps": solver.step_count, "time": solver.t, "converged": solver.converged,
               "describe": solver.describe(), "timers": dict(solver.timers)}
        try:
            res["validation"] = validate_structured(solver, self.probe_log)
            for ch in res["validation"]["checks"]:
                mark = "PASS" if ch.get("pass") else "CHECK"
                ref = f" (ref {ch['reference']:g})" if ch.get("reference") is not None else ""
                self.log(f"[validation] {mark} {ch['name']}: {ch['value']:.4g} {ch.get('unit', '')}{ref}")
        except Exception as exc:
            self.log(f"validation skipped: {exc}", "warn")
        self.result = res
        self._publish_frame(solver, force=True)
        status = "stopped" if self._stop.is_set() else ("converged" if solver.converged else "finished")
        self.set_status(status, result=_jsonable(res))

    # ---------------- shared iteration loop ----------------
    def _loop(self, solver, label: str, publish_frames: bool = True):
        c = solver.case
        mon = max(1, int(getattr(c, "monitor_interval", 10) or 10))
        # algebraic/conservation diagnostics (unstructured solvers): a multiple of the monitor
        # interval, at least every 10 iterations, and always at the end
        diag_every = mon * max(1, -(-10 // mon)) if hasattr(solver, "diagnostics") else 0
        ckpt_every = float(self.spec.get("checkpoint_seconds", 0) or 0)
        writer = CheckpointWriter(os.path.join(self.workdir, "checkpoints", self.id)) if ckpt_every > 0 else None
        last_frame = 0.0
        last_ckpt = time.time()
        self.set_status("running", label=label)
        t_start = time.perf_counter()
        steps0 = solver.step_count
        cells = getattr(solver, "nc", None) or (solver.nx * solver.ny)
        while not self._stop.is_set():
            # A short case may already have converged during backend timing.
            if not solver.finished:
                solver.step()
            k = solver.step_count
            if k % mon == 0 or solver.finished:
                r = solver.residuals()
                elapsed = time.perf_counter() - t_start
                rate = (k - steps0) / elapsed if elapsed > 0 else 0.0
                ev = {"type": "residuals", "job": self.id, "label": label, "step": k, "t": getattr(solver, "t", k),
                      "dt": getattr(solver, "dt", None), "scaled": r["scaled"], "raw": r["raw"],
                      "steps_per_s": rate, "mcells_per_s": rate * cells / 1e6}
                if hasattr(solver, "kinetic_energy"):
                    ev["ke"] = solver.kinetic_energy()
                    nu = solver.nusselt("left") if solver.energy else None
                    if nu is not None:
                        ev["nusselt"] = nu
                    if solver.case.probes:
                        pv = solver.sample_probes()[0]
                        ev["probe"] = pv
                        self.probe_log["t"].append(solver.t)
                        self.probe_log["u"].append(pv[0])
                        self.probe_log["v"].append(pv[1])
                if hasattr(solver, "last_linear"):
                    ev["linear"] = solver.last_linear
                if diag_every and (k % diag_every == 0 or solver.finished):
                    from ..unstructured.diagnostics import summary

                    try:
                        ev["diagnostics"] = summary(solver.diagnostics())
                    except Exception as exc:  # monitoring must never stop a run
                        self.log(f"diagnostics disabled for this run: {exc}", "warn")
                        diag_every = 0
                ev["timers"] = dict(solver.timers)
                self.hub.publish(_jsonable(ev))
                if not all(np.isfinite(v) for v in r["raw"].values()):
                    raise FloatingPointError("solution diverged (non-finite residuals)" + divergence_context(solver))
            now = time.time()
            if publish_frames and now - last_frame >= self.frame_interval:
                self._publish_frame(solver)
                last_frame = now
            if writer and now - last_ckpt >= ckpt_every:
                writer.submit(f"step{k:08d}", solver.state_dict(), {"case": _jsonable(c.to_dict()), "label": label})
                last_ckpt = now
            if solver.finished:
                break
        if writer:
            writer.submit(f"step{solver.step_count:08d}", solver.state_dict(),
                          {"case": _jsonable(c.to_dict()), "label": label})
            writer.close()
            self.log(f"checkpoints: {len(writer.written)} written to {writer.directory} "
                     f"({writer.bytes_written / 1e6:.1f} MB in {writer.seconds:.2f} s, overlapped)")

    def _check_physical(self, solver, ucase, units, unit_guess, unit_why):
            """Refuse to present a blown-up solution as a result: a finite but absurd velocity field
            (the run did not converge and the speeds are far above any boundary speed) is a failed run."""
            if self._stop.is_set() or solver.converged:
                return
            try:
                speed = np.asarray(solver.fields()["velocity-magnitude"], dtype=float)
            except Exception:
                return
            ref = 0.0
            for b in ucase.boundaries.values():
                if b.kind == "inlet":
                    u = b.normal_speed if b.normal_speed is not None else (np.linalg.norm(b.velocity) if b.velocity else 0.0)
                    ref = max(ref, float(u))
            if ref <= 0.0:
                return
            top = float(np.max(speed)) if speed.size else 0.0
            if np.isfinite(top) and top <= 50.0 * ref:
                return
            why = f"solution is unphysical: maximum speed {top:.3g} m/s against an inlet speed of {ref:g} m/s"
            if units == "m" and unit_guess != "m":
                why += f". Likely cause: {unit_why}, read as metres. Set the mesh length unit to {unit_guess}"
            raise FloatingPointError(why + divergence_context(solver))

    def _publish_frame(self, solver, force: bool = False):
        if hasattr(solver, "nx"):
            self.hub.publish(self.structured_frame(solver, self.view_field))
        elif solver.dim == 2:
            self.hub.publish(self.unstructured_frame(solver, self.view_field))

    def structured_frame(self, solver, field: Optional[str] = None) -> dict:
        names = ["velocity-magnitude", "x-velocity", "y-velocity", "pressure", "vorticity", "stream-function"]
        if solver.energy:
            names.insert(0, "temperature")
        field = field if field in names else names[0]
        f = solver.fields([field])[field]
        img = _downsample(f, self.max_frame)
        u, v = solver.fields(["x-velocity", "y-velocity"]).values()
        nv = 64
        uu, vv = _downsample(u, nv), _downsample(v, nv)
        lo, hi = _display_range(field, f)
        return {"type": "frame", "mesh": "structured", "field": field, "fields": names,
                "nx": img.shape[0], "ny": img.shape[1], "lx": solver.case.lx, "ly": solver.case.ly,
                "data": _b64(img.T), "min": lo, "max": hi,
                "vnx": uu.shape[0], "vny": uu.shape[1], "u": _b64(uu.T), "v": _b64(vv.T),
                "step": solver.step_count, "t": solver.t, "grid": [solver.nx, solver.ny]}

    def unstructured_frame(self, solver, field: Optional[str] = None) -> dict:
        f = solver.fields()
        for k, v in (getattr(self, "extra_fields", None) or {}).items():
            if len(v) == solver.nc:
                f[k] = v
        names = list(f.keys())
        default = "mach-number" if "mach-number" in f else "temperature" if "temperature" in f else "velocity-magnitude"
        field = field if field in names else default
        vals = f[field]
        lo, hi = _display_range(field, vals)
        ev = {"type": "frame", "mesh": "unstructured", "field": field, "fields": names,
              "data": _b64(vals), "min": lo, "max": hi,
              "step": solver.iteration, "t": solver.iteration, "cells": solver.nc}
        physical_time = getattr(solver, "t", None)
        if physical_time is not None and getattr(getattr(solver, "case", None), "unsteady", False):
            ev["physical_time"] = physical_time
        if "x-velocity" in f and "y-velocity" in f and "z-velocity" not in f:
            ev["u"], ev["v"] = _b64(f["x-velocity"]), _b64(f["y-velocity"])  # streamlines and vectors
        return ev

    def _certify(self, solver, levels: int):
        """Mesh certificate (see unstructured/certify.py): refine, re-solve, put error bands on the
        reported numbers. Returns (finest solver, certificate) or (solver, None) when it does not apply."""
        from ..unstructured.certify import certify, format_certificate
        from ..unstructured.simple import SimpleSolver

        why = None
        if not isinstance(solver, SimpleSolver):
            why = "conjugate (fluid + solid) cases are not refined yet"
        elif solver.dim == 3 and np.any(np.diff(solver.mesh.face_ptr) != 4):
            why = "3-D mesh certificates require hexahedral cells"
        elif solver.case.unsteady:
            why = "it applies to steady runs"
        elif solver.mesh.periodic:
            why = "meshes with periodic zones are not refined yet"
        elif not solver.converged:
            why = "the run did not reach its residual target; converge it first"
        if why:
            self.log(f"Mesh certificate skipped: {why}", "warn")
            return solver, None

        def run(s, level):
            self.solver = s
            self.mesh = s.mesh
            self.extra_fields = {}
            self.hub.publish(self.mesh_geometry_event(s.mesh))
            self._loop(s, label=f"certificate level {level}")

        cert = certify(solver, levels=max(2, min(3, levels)), run=run, log=self.log)
        fine = cert.pop("solver")
        cert.pop("mesh")
        self.extra_fields = {"mesh-error-estimate": cert.pop("error_map")}
        for line in format_certificate(cert):
            self.log("[certificate] " + line.strip())
        return fine, cert

    def _record_body_forces(self, solver, ucase):
        """Drag and lift coefficients of the immersed body after every time step of a transient run
        (the mean drag and the shedding frequency are what such a run is for). Returns the log or None."""
        zone = getattr(self, "body_zone", None)
        if not (ucase.unsteady and zone and hasattr(solver, "_advance_time") and hasattr(solver, "wall_forces")):
            return None
        q = 0.5 * ucase.density * ucase.ref_velocity ** 2 * ucase.ref_area
        log = {"t": [], "cd": [], "cl": [], "zone": zone}
        advance = solver._advance_time

        def advance_and_record():
            advance()
            f = solver.wall_forces().get(zone)
            if f is not None:
                log["t"].append(float(solver.time))
                log["cd"].append(float(f["total"][0]) / q)
                log["cl"].append(float(f["total"][1]) / q)

        solver._advance_time = advance_and_record
        return log

    def _body_force_report(self, log, ucase) -> dict:
        """Mean drag, lift amplitude and Strouhal number over the second half of the run."""
        from ..validation.checks import strouhal

        t, cd, cl = (np.asarray(log[k], dtype=float) for k in ("t", "cd", "cl"))
        keep = t >= t[0] + 0.5 * (t[-1] - t[0])
        length = ucase.ref_area  # per unit depth in 2-D: the cross-flow size of the body
        st = strouhal(t, cl, length=length, speed=ucase.ref_velocity, discard=0.5)
        amp = float(0.5 * (cl[keep].max() - cl[keep].min()))
        out = {"zone": log["zone"], "cd_mean": float(cd[keep].mean()), "cl_amplitude": amp, "strouhal": st,
               "window": [float(t[keep][0]), float(t[-1])], "steps": int(t.size)}
        shedding = st is not None and amp > 1e-3
        out["shedding"] = bool(shedding)
        out["lines"] = [f"{log['zone']}: mean Cd {out['cd_mean']:.4g}, lift amplitude {amp:.3g}"
                        + (f", Strouhal number {st:.4g}" if shedding else "")
                        + f" (t = {out['window'][0]:.4g} to {out['window'][1]:.4g} s)"]
        if not shedding:
            out["lines"].append("the lift did not oscillate in this window: shedding has not set in yet (run longer) "
                                "or the flow is steady at this Reynolds number")
        return out

    # ---------------- compressible (density-based) ----------------
    def _run_compressible(self, mesh, setup, reasons):
        """A case that needs the density-based solver: ideal-gas density or a far-field boundary.

        Models, gas properties and boundary values come from the Fluent case file when it has
        settings; ``spec["compressible"]`` (CompressibleCase fields, per-zone boundaries) overrides them."""
        from ..compressible.checks import compare_with_fluent, format_comparison, physical_checks
        from ..compressible.run import build_case
        from ..compressible.solver import CompressibleSolver
        from ..fluent.case_settings import compressible_spec
        from ..unstructured.autoconfig import UNIT_FACTORS, guess_units

        self.log("Solver: density-based compressible (" + ("; ".join(reasons) or "requested") + ")")
        cspec, notes = compressible_spec(mesh, setup or {})
        if setup is None:
            self.log("The file has no case settings (a mesh-only file): boundary values are the defaults "
                     "(101325 Pa, 300 K, Mach 0) unless given. Set them, or load the .cas.h5 instead.", "warn")
        user = dict(self.spec.get("compressible") or {})
        for name, bc in (user.pop("boundaries", None) or {}).items():
            cspec["boundaries"][name] = {**cspec["boundaries"].get(name, {}), **bc}
        cspec.update(user)
        cd = self.spec.get("case") or {}
        # the dashboard's and the CLI's iteration limit is the pressure-based solver's (a few thousand);
        # the density-based one counts pseudo-time steps and needs more of them
        cspec.setdefault("max_iter", max(int(cd.get("max_iter") or 0), 20000))
        cspec.setdefault("tol", float(cd.get("tol") or 1e-5))
        cspec.setdefault("name", cd.get("name") or mesh.name)
        units = self.spec.get("mesh_units") or "m"
        if setup is not None:
            units = "m"  # a case file is in metres: Fluent scales the mesh when it is read
        elif units == "auto":
            units, why = guess_units(mesh)
            self.log(f"Units: {why}" + ("; the mesh is scaled to metres" if units != "m" else ""))
        if UNIT_FACTORS[units] != 1.0:
            from ..mesh.unstructured import scale_mesh

            mesh = scale_mesh(mesh, UNIT_FACTORS[units])
        for n in notes:
            self.log(n)
        self.setup_notes = notes
        self.mesh = mesh
        backend = cd.get("backend") or "auto"
        if backend == "auto":
            backend = "numpy"  # the flux kernels are native C++ on the CPU; the GPU path is opt-in
        case = build_case(mesh, cspec, backend)
        self.case = case
        self.set_status("planning", name=case.name)
        self.log(f"Mesh {mesh.name}: {mesh.n_cells:,} cells, {mesh.n_faces:,} faces, {mesh.dim}D"
                 + (", axisymmetric" if case.axisymmetric else ""))
        # A rough count of the arrays held per cell and per face (state, gradients, limiter, fluxes,
        # geometry, incidence matrices); not measured on large cases. It exists to refuse a case that
        # would push the machine into swap, with a sentence instead of a frozen desktop.
        need = 8 * (70 * mesh.n_cells + 45 * mesh.n_faces)
        try:
            import psutil  # type: ignore

            free = int(psutil.virtual_memory().available)
        except Exception:
            free = 0
        if free:
            from ..hardware.memory import fmt_bytes

            self.log(f"Memory: about {fmt_bytes(need)} estimated for {mesh.n_cells:,} cells, {fmt_bytes(free)} free")
            if need > 0.9 * free:
                raise MemoryError(f"the density-based solver needs about {fmt_bytes(need)} for {mesh.n_cells:,} cells "
                                  f"and {mesh.n_faces:,} faces (estimate); {fmt_bytes(free)} of memory is free")
        solver = CompressibleSolver(mesh, case)
        self.solver = solver
        desc = solver.describe()
        models = {"smagorinsky": "Smagorinsky LES", "k-omega-sst": "RANS k-omega SST", "laminar": "laminar Navier-Stokes"}
        model = models[case.turbulence] if case.viscous else "Euler"
        dev = solver.be.device.upper()
        plan = {"backend": solver.be.name, "device": solver.be.device, "precision": str(solver.dtype), "memory": {},
                "pressure": "-", "diffusion": "explicit", "measured_ms_per_step": {}, "fmg": [],
                "placements": [
                    {"stage": "Inviscid flux", "device": dev, "method": f"HLLC, order {case.order}, "
                     f"{case.limiter} limiter ({solver.flux_kernel})", "reason": "shock-capturing, conservative"},
                    {"stage": "Time integration", "device": dev,
                     "method": "implicit Euler, local time step, CFL ramp" if case.time == "steady-implicit" else case.time,
                     "reason": f"CFL {case.cfl:g} to {case.cfl_max:g}"},
                    {"stage": "Model", "device": dev, "method": model, "reason": "; ".join(reasons)}],
                "notes": [model + (", axisymmetric" if case.axisymmetric else "")]}
        self.plan = plan
        self.hub.publish({"type": "plan", "plan": plan, "describe": desc})
        if mesh.dim == 2:
            self.hub.publish(self.mesh_geometry_event(mesh))
        t_solve = time.perf_counter()
        self._loop(solver, label="density-based")
        res = {"iterations": solver.iteration, "converged": bool(solver.converged), "describe": desc,
               "conservation_certificate": solver.conservation_certificate(),
               "timers": dict(solver.timers), "mass_balance": solver.mass_balance()}
        res["validation"] = {"checks": physical_checks(solver)}
        for ch in res["validation"]["checks"]:
            self.log(f"[validation] {'PASS' if ch['pass'] else 'CHECK'} {ch['name']}: {ch['value']:.4g} {ch.get('unit', '')}")
        if self.spec.get("compare"):
            res["comparison"] = compare_with_fluent(solver, self.spec["compare"])
            for line in format_comparison(res["comparison"]):
                self.log("[compare] " + line)
        lo, hi = mesh.bounding_box()
        res["summary"] = {"seconds": time.perf_counter() - t_solve, "cells": int(mesh.n_cells), "units": units,
                          "extent": [float(v) for v in (hi - lo)], "turbulence": model, "energy": True,
                          "algorithm": "density-based", "notes": notes, "reference_values": False}
        mb = res["mass_balance"]
        self.log("Mass flow out of each boundary" + (" (per radian)" if case.axisymmetric else "") + ": "
                 + ", ".join(f"{k} {v:.5g}" for k, v in mb.items()))
        self.result = res
        if mesh.dim == 2:
            self.hub.publish(self.unstructured_frame(solver, self.view_field))
        status = "stopped" if self._stop.is_set() else ("converged" if solver.converged else "finished")
        self.set_status(status, result=_jsonable(res))

    # ---------------- unstructured (Fluent mesh) ----------------
    def _run_unstructured(self, mesh=None, ucase=None):
        from ..hardware.memory import fmt_bytes
        from ..hardware.planner import plan_unstructured
        from ..unstructured.case import UnstructuredCase, default_boundaries, default_periodic_pairs

        info = {}
        if mesh is None and self.spec.get("preset"):
            from ..unstructured.presets import make_unstructured_preset

            mesh, ucase, info = make_unstructured_preset(self.spec["preset"], **(self.spec.get("params") or {}))
            for k, v in (self.spec.get("overrides") or {}).items():
                if not hasattr(ucase, k):
                    raise ValueError(f"unknown case field {k!r}")
                setattr(ucase, k, v)
        self.info = info
        if mesh is None:
            mesh = self.meshes.get(self.spec.get("mesh_id"))
            if mesh is None:
                raise ValueError("no mesh uploaded (mesh_id not found)")
        self.mesh = mesh
        want = self.spec.get("solver") or ("auto" if self.spec.get("auto") else "incompressible")
        if ucase is None and want != "incompressible":
            from ..fluent.case_settings import choose_solver

            setup = getattr(mesh, "fluent_setup", None)
            kind, reasons = choose_solver(mesh, setup)
            if want == "compressible" or kind == "compressible":
                return self._run_compressible(mesh, setup, reasons)
        if ucase is None:
            cd = dict(self.spec.get("case") or {})
            bnd = default_boundaries(mesh)
            for k, v in (cd.pop("boundaries", None) or {}).items():
                if k not in bnd:  # a misspelt zone would otherwise be ignored without a word
                    raise ValueError(f"boundary condition given for {k!r}, which is not a boundary zone of this mesh "
                                     f"(zones: {', '.join(sorted(bnd))})")
                bnd[k] = v
            ucase = UnstructuredCase(boundaries=bnd, **cd)
            if not ucase.periodic:
                ucase.periodic = default_periodic_pairs(mesh, ucase.boundaries)
        units = self.spec.get("mesh_units") or "m"
        from ..unstructured.autoconfig import guess_units

        unit_guess, unit_why = guess_units(mesh)  # of the file as read, before any scaling
        if units == "auto":
            units = unit_guess
            if units != "m":
                self.log(f"Units: {unit_why}; the mesh is scaled to metres. If the file really is in metres, set the "
                         "mesh length unit to m.", "warn")
            else:
                self.log(f"Units: {unit_why}")
        if self.spec.get("auto") or units != "m":
            from ..unstructured.autoconfig import auto_configure

            if self.spec.get("auto"):
                mesh, notes, auto_applied = auto_configure(mesh, ucase, units=units)
                self.body_zone = auto_applied.get("body_zone")
            else:
                from ..mesh.unstructured import scale_mesh
                from ..unstructured.autoconfig import UNIT_FACTORS

                mesh = scale_mesh(mesh, UNIT_FACTORS[units])
                notes = [f"mesh scaled by {UNIT_FACTORS[units]:g} ({units} -> m)"]
            self.mesh = mesh
            self.setup_notes = list(notes)
            for n in notes:
                self.log(n)
        self.case = ucase
        self.set_status("planning", name=ucase.name)
        self.log(f"Mesh {mesh.name}: {mesh.n_cells:,} cells, {mesh.n_faces:,} faces, {mesh.dim}D")
        self.progress(0.03, "Reading the case")
        uplan, solver = plan_unstructured(mesh, ucase, log=self.log, progress=self.progress)
        self.progress(1.0, "Ready")
        be = get_backend(uplan.backend)
        est = uplan.memory.get(uplan.backend)
        if est:
            self.log(f"Memory budget: ~{fmt_bytes(est['required'])} of {fmt_bytes(est['available'])} free on {be.device}")
        for name, why in uplan.skipped.items():
            self.log(f"Planner: {name} {why}", "warn" if "fit" in why else "info")
        self.log(f"Planner: {be.name} ({be.device}), {uplan.reason}")
        if info:
            from ..unstructured.presets import apply_initial_condition

            if info.get("init") and solver.iteration:
                from ..unstructured.conjugate import make_solver
                solver = make_solver(mesh, ucase, backend=be)
            apply_initial_condition(solver, info)
        self.solver = solver
        desc = solver.describe()
        from ..unstructured.diagnostics import pressure_matrix_properties

        pm = pressure_matrix_properties(getattr(solver, "flow", solver))  # None if no iteration was timed
        if pm is None:
            p_reason = "AMG makes the elliptic solve mesh-size independent (CG conditions checked after the run)"
        elif pm["cg_applicable"]:
            p_reason = ("CG applies: the assembled matrix is symmetric, weakly diagonally dominant with non-positive "
                        "off-diagonals (positive semi-definite); AMG makes the solve mesh-size independent")
        else:
            p_reason = f"WARNING: CG conditions not met by the assembled matrix: {pm}"
            self.log(p_reason, "warn")
        plan = {
            "backend": be.name, "device": be.device, "precision": desc["precision"],
            "pressure": desc["pressure_solver"], "diffusion": "implicit",
            "memory": uplan.memory, "measured_ms_per_step": uplan.measured_ms_per_iteration, "fmg": [],
            "placements": [
                {"stage": "Mesh import & FV geometry", "device": "CPU", "method": "vectorised NumPy (once)",
                 "reason": f"{desc['setup_seconds']} s, max non-orthogonality {desc['max_non_orthogonality_deg']} deg"},
                {"stage": "Gradients, assembly, momentum", "device": be.device.upper(),
                 "method": "least-squares gradients, CSR assembly, Jacobi-BiCGSTAB", "reason": uplan.reason},
                {"stage": "Pressure correction", "device": be.device.upper(), "method": desc["pressure_solver"],
                 "reason": p_reason},
                {"stage": "AMG hierarchy setup", "device": "CPU", "method": "smoothed aggregation, rebuilt every 10 its",
                 "reason": "irregular graph work stays on the host"},
            ],
            "notes": [f"{ucase.algorithm}, {ucase.scheme}, relax u={ucase.relax_u} p={desc.get('relax_p', ucase.relax_p)}",
                      f"viscous model: {ucase.turbulence}; radiation: {ucase.radiation}; "
                      + (f"transient {ucase.time_scheme} dt={ucase.dt}" if ucase.unsteady else "steady")],
        }
        self.plan = plan
        self.hub.publish({"type": "plan", "plan": plan, "describe": desc})
        if mesh.dim == 2:
            self.hub.publish(self.mesh_geometry_event(mesh))
        if units == "m" and unit_guess != "m":
            self.log(f"Units: {unit_why}. The file is read as metres; if it was drawn in {unit_guess}, set the mesh "
                     f"length unit to {unit_guess} (otherwise Re and the physics are wrong).", "warn")
        t_solve = time.perf_counter()
        force_log = self._record_body_forces(solver, ucase)
        try:
            self._loop(solver, label="transient" if ucase.unsteady else "SIMPLE")
        except FloatingPointError as exc:
            if units == "m" and unit_guess != "m":
                raise FloatingPointError(f"{exc}. Likely cause: {unit_why}, read as metres. Set the mesh length unit to "
                                         f"{unit_guess}") from exc
            raise
        self._check_physical(solver, ucase, units, unit_guess, unit_why)
        certificate = None
        if self.spec.get("certify") and not self._stop.is_set():
            coarse_iterations = solver.iteration
            solver, certificate = self._certify(solver, int(self.spec["certify"]))
            if certificate is not None:
                self.solver, self.mesh, mesh = solver, solver.mesh, solver.mesh
                certificate["coarse_iterations"] = coarse_iterations
        res = {"iterations": solver.iteration, "converged": solver.converged, "describe": desc,
               "timers": dict(solver.timers), "mass_balance": solver.mass_balance(),
               "stability_rollbacks": list(getattr(solver, "guard_events", []))}
        flow = getattr(solver, "flow", solver)
        try:
            res["wall_report"] = flow.wall_report()
            res["periodic_mass_flow"] = flow.periodic_mass_flow()
            # local continuity: the net mass balance of a closed domain is zero by construction.
            # max_i |m_i| / (sum_f |F_f| / n_cells), on the final corrected fluxes
            imb = flow.be.to_numpy(flow.fv.net_outflow(flow.F, flow.Fb))
            scale = float(np.abs(flow.be.to_numpy(flow.F)).sum() + np.abs(flow.be.to_numpy(flow.Fb)).sum())
            res["continuity_local_max"] = float(np.abs(imb).max() / max(scale, 1e-300) * imb.size)
        except Exception as exc:  # reports must never fail a finished run
            self.log(f"reports skipped: {exc}", "warn")
        try:
            res["diagnostics"] = solver.diagnostics()
            res["pressure_matrix"] = pressure_matrix_properties(flow)
            self.log(_diagnostics_line(res["diagnostics"]))
        except Exception as exc:  # diagnostics must never fail a finished run
            self.log(f"diagnostics skipped: {exc}", "warn")
        if certificate is not None:
            res["certificate"] = certificate
        if force_log and len(force_log["t"]) > 64:
            res["unsteady_forces"] = self._body_force_report(force_log, ucase)
            for line in res["unsteady_forces"]["lines"]:
                self.log("[report] " + line)
        lo, hi = mesh.bounding_box()
        # what the run was, in the terms a user set it up in (the dashboard's summary line)
        res["summary"] = {"seconds": time.perf_counter() - t_solve, "cells": int(mesh.n_cells), "units": units,
                          "extent": [float(v) for v in (hi - lo)], "turbulence": ucase.turbulence,
                          "energy": bool(ucase.energy), "algorithm": desc.get("solver"),
                          "notes": list(getattr(self, "setup_notes", []) or []),
                          # Cd/Cl mean something only with reference values (set for an immersed body, or by the user)
                          "reference_values": ucase.ref_velocity != 1.0 or ucase.ref_area != 1.0}
        if ucase.unsteady:
            res["time"] = flow.time
        try:
            from ..validation.checks import validate_unstructured

            res["validation"] = validate_unstructured(flow, info)
            for ch in res["validation"]["checks"]:
                mark = "PASS" if ch.get("pass") else "CHECK"
                ref = f" (ref {ch['reference']:.4g})" if isinstance(ch.get("reference"), (int, float)) else ""
                self.log(f"[validation] {mark} {ch['name']}: {ch['value']:.4g} {ch.get('unit', '')}{ref}")
        except Exception as exc:
            self.log(f"validation skipped: {exc}", "warn")
        self.result = res
        for z, rep in (res.get("wall_report") or {}).items():
            extra = "".join(f", {lab} {rep[k]:.4g}" for k, lab in (("heat_flow_conv", "Q_conv"), ("heat_flow_rad", "Q_rad"))
                            if k in rep)
            self.log(f"[report] wall {z}: F=({', '.join(f'{v:.4g}' for v in rep['force_total'])}) "
                     f"Cd={rep['cd']:.4g} Cl={rep['cl']:.4g} y+ avg {rep['yplus_avg']:.3g} max {rep['yplus_max']:.3g}"
                     f" Cf avg {rep['cf_avg']:.4g}{extra}")
        for k, v in (res.get("periodic_mass_flow") or {}).items():
            self.log(f"[report] periodic mass flow {k}: {v:.6g}")
        if "continuity_local_max" in res:
            self.log("[report] local continuity: max cell imbalance / (sum of |face mass fluxes| per cell) "
                     f"{res['continuity_local_max']:.3e}")
        for ev in res["stability_rollbacks"]:
            self.log(f"Stability guard: diverging at iteration {ev['detected_at']}, continuing from the state of iteration "
                     f"{ev['restored_to']} with pressure relaxation {ev['relax_p']}", "warn")
        mb = res["mass_balance"]
        net = sum(mb.values())
        self.log(f"Mass balance: net {net:.3e} ({', '.join(f'{k} {v:.4g}' for k, v in mb.items())})")
        if mesh.dim == 2:
            self.hub.publish(self.unstructured_frame(solver, self.view_field))
        status = "stopped" if self._stop.is_set() else ("converged" if solver.converged else "finished")
        self.set_status(status, result=_jsonable(res))

    @staticmethod
    def mesh_geometry_event(mesh) -> dict:
        ptr, loops = mesh.cell_polygons_2d()
        lo, hi = mesh.bounding_box()
        # boundary faces (two node ids and the zone's index into ``zones``), to highlight a zone on the picture
        zs = [z for z in mesh.boundary_zones()]
        zidx = {z.id: i for i, z in enumerate(zs)}
        bf = np.nonzero(mesh.neighbour < 0)[0]
        a0, a1 = mesh.face_nodes[mesh.face_ptr[bf]], mesh.face_nodes[mesh.face_ptr[bf] + 1]
        zi = np.array([zidx.get(int(z), -1) for z in mesh.face_zone[bf]], dtype=np.int32)
        segs = np.stack([a0, a1, zi], axis=1).astype(np.int32)
        return {"type": "geometry", "zones": [{"name": z.name, "type": z.type} for z in zs],
                "segs": base64.b64encode(segs.tobytes()).decode(), "nodes": _b64(mesh.nodes[:, :2].ravel()),
                "ptr": base64.b64encode(ptr.astype(np.int32).tobytes()).decode(),
                "loops": base64.b64encode(loops.astype(np.int32).tobytes()).decode(),
                "bbox": [float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])], "cells": mesh.n_cells}

    # ---------------- exports ----------------
    def export_package(self, outdir: str) -> dict:
        """Write the Fluent hand-off package for this job; returns {kind: path}."""
        from ..fluent.convert import structured_boundary_specs, structured_mesh, structured_solution_points
        from ..fluent.export import write_interpolation_file, write_journal, write_pyfluent_script
        from ..mesh.fluent_msh import write_fluent_mesh

        os.makedirs(outdir, exist_ok=True)
        s = self.solver
        if s is None:
            raise RuntimeError("no solution yet")
        base = "flowtrace"
        files = {}
        if hasattr(s, "nx"):
            mesh = structured_mesh(s.case, s.solid_h)
            sp = structured_solution_points(s)
            pts, fields = sp["points"], sp["fields"]
            bnd = structured_boundary_specs(s.case)
            energy = s.energy
            nu = s.case.nu
            models = {}
        else:
            mesh = s.mesh
            pts = s.cell_centres()
            f = s.fields()
            fields = {k: v for k, v in f.items() if k in ("x-velocity", "y-velocity", "z-velocity", "pressure", "temperature",
                                                          "turb-kinetic-energy", "specific-diss-rate", "turb-diss-rate")
                      or k in s.case.species}
            bnd = {k: _jsonable(v.__dict__) for k, v in s.zone_specs.items()}
            energy = s.energy
            nu = s.case.viscosity / s.case.density
            models = {"viscous": s.case.turbulence, "radiation": s.case.radiation, "unsteady": s.case.unsteady,
                      "dt": s.case.dt}
        files["msh"] = os.path.join(outdir, base + ".msh")
        write_fluent_mesh(mesh, files["msh"])
        files["ip"] = write_interpolation_file(os.path.join(outdir, base + ".ip"), pts, fields)
        files["jou"] = write_journal(os.path.join(outdir, "run_fluent.jou"), base + ".msh", base + ".ip",
                                     energy=energy, **models)
        files["py"] = write_pyfluent_script(os.path.join(outdir, "run_pyfluent.py"), base + ".msh", base + ".ip",
                                            dim=mesh.dim, energy=energy, boundaries=bnd, viscosity=nu,
                                            turbulence=models.get("viscous", "laminar"),
                                            radiation=models.get("radiation", "off"))
        csv = os.path.join(outdir, base + "_cells.csv")
        cols = ["x", "y", "z"][:pts.shape[1]] + list(fields)
        np.savetxt(csv, np.column_stack([pts] + [fields[k] for k in fields]), delimiter=",",
                   header=",".join(cols), comments="")
        files["csv"] = csv
        readme = os.path.join(outdir, "README_FLUENT.txt")
        with open(readme, "w", encoding="utf-8") as fh:
            fh.write(
                "FlowTrace -> Ansys Fluent hand-off\n"
                "==================================\n"
                f"{base}.msh          mesh with named zones (File > Read > Mesh)\n"
                f"{base}.ip           solution for File > Interpolate > Read and Interpolate (warm start)\n"
                "run_fluent.jou        batch:  fluent 2ddp -g -t4 -i run_fluent.jou\n"
                "run_pyfluent.py       PyFluent:  python run_pyfluent.py\n"
                f"{base}_cells.csv     cell-centre values for post-processing\n\n"
                "Boundary conditions used by FlowTrace (set the same in Fluent):\n"
                + "\n".join(f"  {k}: {v}" for k, v in bnd.items()) + "\n")
        files["readme"] = readme
        return files


def is_input_error(exc: BaseException) -> bool:
    """An error in what the user asked for (missing or unreadable file, malformed mesh, unknown
    zone, unavailable backend, not enough memory), reported in one line rather than as a fault."""
    from ..hardware.backend import BackendUnavailable

    return isinstance(exc, (OSError, ValueError, MemoryError, BackendUnavailable))


def divergence_context(solver) -> str:
    """What a diverged pressure-based run tells about its likely cause (empty for other solvers)."""
    import math

    flow = getattr(solver, "flow", solver)
    if not hasattr(flow, "guard_events") or not hasattr(flow, "fv"):
        return ""
    theta = float(flow.fv.non_orthogonality_deg)
    limit = math.cos(math.radians(theta)) ** 2
    parts = [f" at iteration {flow.iteration}; maximum mesh non-orthogonality {theta:.1f} deg"]
    if not flow.guard_enabled:
        parts.append(f"; relax_p = {flow.relax_p:g} was set explicitly, so the stability guard was off")
    elif flow.guard_exhausted_at is not None:
        parts.append(f"; the stability guard lowered relax_p to {flow.relax_p:.3g} in {len(flow.guard_events)} "
                     f"rollback(s) and could not go lower (floor {flow.GUARD_MIN_RELAX:g})")
    if theta > 5.0:
        parts.append(f". On uniformly skewed quads SIMPLE/SIMPLEC was measured stable for relax_p below about "
                     f"cos^2(non-orthogonality) = {limit:.2f} (docs/theory/simplec.md, skewed meshes); "
                     "reduce the skew of the mesh, or leave relax_p automatic")
    return "".join(parts)


def _fmt_metric(v) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, float) and not np.isfinite(v):
        return "non-finite"
    return f"{v:.2e}"


def _diagnostics_line(d: dict) -> str:
    """One log line with the headline numbers of SimpleSolver.diagnostics()."""
    from ..unstructured.diagnostics import summary

    s = summary(d)
    if not s:
        return "[diagnostics] not available: " + str(d.get("reason", "no completed iteration"))
    line = (f"[diagnostics] iteration {s['iteration']}: momentum row-scaled residual pre-solve "
            f"{_fmt_metric(s['momentum_pre_row_scaled'])}, after the linear solve "
            f"{_fmt_metric(s['momentum_solve_row_scaled'])}; local continuity predictor "
            f"{_fmt_metric(s['continuity_predictor_local_max'])}, corrected "
            f"{_fmt_metric(s['continuity_corrected_local_max'])}; global boundary imbalance "
            f"{_fmt_metric(s['continuity_global_relative'])}; change per iteration u "
            f"{_fmt_metric(s['velocity_change'])}, p {_fmt_metric(s['pressure_change'])}; "
            + ("all values finite" if s["finite"] else "NON-FINITE VALUES PRESENT"))
    if d.get("rolled_back"):
        line += " (this iteration was rolled back by the stability guard)"
    return line


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating,)):
        v = float(o)
        return v if np.isfinite(v) else None
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if hasattr(o, "__dataclass_fields__"):
        from dataclasses import asdict

        return _jsonable(asdict(o))
    return o
