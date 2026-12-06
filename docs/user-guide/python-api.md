# Python API and case files

Everything the CLI does is available from Python. Cases are plain dataclasses that round-trip
through JSON, so the dashboard, the CLI and scripts all share them.

## Structured solver

```python
from flowtrace.structured.case import lid_driven_cavity
from flowtrace.structured.solver import MACSolver
from flowtrace.hardware.backend import get_backend

s = MACSolver(lid_driven_cavity(re=400, n=128), backend=get_backend("auto"))
while not s.finished:
    s.step()
    if s.step_count % 10 == 0:
        s.residuals()            # also drives the steady-state test
(y, u), (x, v) = s.centerline()
fields = s.fields()              # cell-centred NumPy arrays (x-velocity, pressure, vorticity, ...)
```

## Unstructured solver

```python
from flowtrace.mesh.fluent_h5 import read_any_mesh
from flowtrace.unstructured.case import BoundarySpec, UnstructuredCase
from flowtrace.unstructured.conjugate import make_solver

mesh, fmt = read_any_mesh("duct.cas.h5")
case = UnstructuredCase(
    boundaries={"inlet": BoundarySpec("inlet", normal_speed=10.0, turb_intensity=0.05),
                "outlet": BoundarySpec("outlet"),
                "heater": BoundarySpec("wall", thermal="flux", value=5e3)},
    density=1.2, viscosity=1.8e-5, energy=True, conductivity=0.026, cp=1006.0,
    turbulence="k-omega-sst", max_iter=5000, tol=1e-5)
solver = make_solver(mesh, case)       # ConjugateSolver if the case has solid zones
while not solver.finished:
    solver.step()
print(solver.mass_balance(), solver.heat_flow())
```

### Unstructured solver options

- `cell_order="rcm"` uses Reverse Cuthill-McKee on the cell adjacency graph,
  including periodic neighbours. The mesh and public fields passed to Fluent
  exporters retain their input cell IDs. Solver buffers use the internal order.
- `scheme="venkatakrishnan"` uses a cellwise limiter and an implicit first-order
  upwind matrix with a deferred second-order correction. Set `venkat_k` to
  adjust the smoothness threshold.
- `rhie_chow="consistent"` includes the previous outer iteration's face-flux
  correction with the relaxed momentum diagonal. It also retains the existing
  transient history term.
- `precision="mixed"` keeps the unstructured pressure-based state and residuals
  in FP64. Krylov corrections run with FP32 sparse matrices and fall back to an
  FP64 solve when refinement fails to reduce the true residual.
- `gpu_krylov="device"` keeps Krylov recurrence scalars on-device and checks
  convergence at batch boundaries. The automatic FP64 path uses the lower-overhead
  native CUDA momentum solver when available. Both modes keep the field arrays
  on the GPU and reuse a geometry-based AMG hierarchy for pressure.


A 3D CuPy pressure-based solver with energy enabled, `radiation="off"` and
`lanes="off"` can call `get_device_pointers()` before stepping to expose
stable CUDA addresses for an external radiation backend. Write the radiative
source in W/m3 in internal cell order and enqueue the work on the returned
CUDA stream. The source feeds the energy equation each step. The pointer
interface supplies solver-owned buffers for convex boundary polygons, temperatures
and absorption. The caller is responsible for its ray tracer and stream ordering.

### Time-dependent momentum forcing

Call `SimpleSolver.set_sources(momentum=force)` before stepping. The function
`force(centres, time)` receives a read-only NumPy array of cell centres and physical
time in seconds. Return a finite array with one force vector per cell, per unit volume.
The solver samples it once per time step at the new physical time, or once at zero
for a steady run. Closed and periodic cases subtract the volume-weighted mean
of the sampled callback. Multiply an acceleration field by density to get the required units.

```python
import numpy as np

from flowtrace.mesh.unstructured import cartesian_mesh_2d, extrude_to_3d
from flowtrace.unstructured.case import UnstructuredCase
from flowtrace.unstructured.simple import SimpleSolver

mesh = extrude_to_3d(cartesian_mesh_2d(8, 16), nz=4, lz=1.0)
case = UnstructuredCase(unsteady=True, dt=0.025, t_end=0.1,
                        scheme="skew-symmetric", periodic=[["left", "right"], ["bottom", "top"]])
solver = SimpleSolver(mesh, case)

def force(centres, time):
    result = np.zeros_like(centres)
    result[:, 0] = case.density * time * np.sin(2 * np.pi * centres[:, 1])
    return result

solver.set_sources(momentum=force)
while not solver.finished:
    solver.step()
```

### Did the iteration really get there? Solver diagnostics

`residuals()` gives Fluent-style scaled residuals. `diagnostics()` says what the latest
iteration achieved on the systems it actually solved. It reports each equation's residual
before and after its linear solve, as componentwise backward errors; the linear solver's real
reduction; local and global continuity before and after the pressure correction; the change of
every field; and whether any value is not finite:

```python
from flowtrace.unstructured.diagnostics import summary

d = solver.diagnostics()               # full report; definitions in the theory manual
s = summary(d)                         # the headline numbers, as in the dashboard and the log
print(s["momentum_solve_row_scaled"], s["continuity_corrected_local_max"], s["finite"])
```

Definitions, normalisations and zero-denominator rules are in
[Solver diagnostics](../theory/diagnostics.md).

### Placement: let the planner decide, and read why

```python
from flowtrace.hardware.planner import plan_unstructured

plan, solver = plan_unstructured(mesh, case)   # times real iterations; keeps the faster solver
print(plan.backend, plan.reason)               # e.g. "numpy", "fastest measured: ..."
print(plan.skipped)                            # devices not used, and why (memory, GPU floor, ...)
```

`plan_structured(case)` does the same for the MAC solver. Its plan starts with the precision
decision (`plan.precision_reason`, and `plan.precision_by_backend` for every candidate). A case
that fits on no device raises `MemoryError` with advice; set `FLOWTRACE_MEMORY_CHECK=off` to
try anyway.

### Boundary kinds

| `BoundarySpec.kind` | Fluent zone types mapped to it | Data |
|---|---|---|
| `wall` | wall | `velocity` or `rotation={"omega", "origin", "axis"}`; `thermal` = adiabatic / temperature / flux / convection with `value` |
| `inlet` | velocity-inlet, mass-flow-inlet | `velocity` vector or `normal_speed`; `value` = temperature; turbulence `turb_intensity`, `turb_viscosity_ratio` or `k`, `omega`, `epsilon` |
| `outlet` | pressure-outlet, outflow, … | static `pressure`; backflow takes `value` and the turbulence values |
| `pressure` | pressure-inlet, inlet-vent | static `pressure`, inflow allowed |
| `symmetry` | symmetry, axis | — |

A convection wall uses `thermal="convection"`, the ambient temperature in
`value` and `heat_transfer_coefficient` in W/(m2 K). For a Fluent warm start,
the generated setup notes record these values for the corresponding wall zone.

### Zones

```python
from flowtrace.mesh.unstructured import make_periodic, set_cell_zone, split_zone

make_periodic(mesh, "inlet", "outlet")                       # translational periodicity
mesh = set_cell_zone(mesh, lambda xc: xc[:, 1] < 0, "plate", "solid")
case.solids = {"plate": {"conductivity": 16.0, "source": 1e5}}  # conjugate heat transfer
case.mrf = {"rotor": {"omega": 157.0, "origin": [0, 0, 0], "axis": [0, 0, 1]}}
```

## Mesh generation helpers

`cartesian_mesh_2d` (quads/triangles, graded `xs`/`ys`, smooth `warp`), `annulus_mesh`,
`extrude_to_3d`, `flowtrace.fluent.convert.masked_block_mesh` (graded blocks minus solid cells)
and `flowtrace.mesh.grading` (geometric node distributions for a target first-cell height).

## Verification tools

```python
from flowtrace.validation.mms import run_simplec
from flowtrace.validation.gci import gci

r = run_simplec((16, 32, 64), triangulate=True, warp=0.05)
print(r.orders)                  # observed order per quantity
g = gci(phi_fine, phi_medium, phi_coarse, h_fine, h_medium, h_coarse)
print(g.observed_order, g.extrapolated, g.gci_fine)
```

## Adaptive meshes, transient cases and conservation

`flowtrace.mesh.refine.adapt_velocity_mesh(mesh, velocity, relative_jump)` takes
cell velocities in input-mesh order. It marks cells on either side of a velocity
jump above the supplied fraction of peak speed and splits marked 2-D polygons
about their centroids. For an externally computed indicator, pass its boolean mask
to `refine_marked_2d(mesh, marked)`. Both functions return the conforming mesh
and a child-to-parent index for transferring intensive cell averages.

`UnstructuredCase(unsteady=True, dt=0.02, adaptive_cfl=0.5)` caps the physical
step at 0.02 seconds, limits it by face throughput and caps step growth at 1.5.
BDF2 uses the ratio of successive steps. The periodic three-dimensional
`periodic_beltrami` preset compares all three velocity components with analytic
viscous decay.

For transient three-dimensional compressible LES, set `turbulence="smagorinsky"`
in `CompressibleCase`. The closure uses a cell-volume filter width, Smagorinsky
coefficient 0.17 and turbulent Prandtl number 0.9. Near-wall resolution and
grid convergence require case-specific checks. Call
`solver.conservation_certificate()` to compare the summed semi-discrete mass
and total-energy residuals with the boundary fluxes at the current state.

Install the `mpi` extra and run `mpiexec -n 2 flowtrace batch mesh.msh --mpi
--set viscosity=0.01,0.02` on one command line to distribute independent CPU
cases across MPI ranks. Paths must be accessible on all ranks.
