# diffcsg

Differentiable constructive solid geometry in NumPy. A CSG tree of parametric primitives returns
its signed distance field together with exact spatial gradients and exact parameter Jacobians.
These drive an L-BFGS-B fit of the CAD parameters to point clouds or to calibrated silhouette and
depth images. The fitted tree compiles to an OpenCASCADE B-Rep with analytic faces and exports as
STEP.

All derivatives are written by hand and propagated in forward mode. There is no autodiff framework
and no GPU code.

![Recovery, convergence, B-Rep IoU and sharpness continuation](figures/diffcsg_inverse_cad.png)

## Install

```
pip install -e ".[dev,bench]"
```

Requires Python 3.11 or newer.

## Example

```python
from diffcsg import (
    CylinderSDF,
    InverseCadOptimizer,
    PointCloudTarget,
    compile_to_brep,
    compare_breps,
)
from diffcsg.assemblies import build_assembly, perturb

hub = build_assembly("flanged_hub")  # tree, build123d ground truth, free-parameter mask
guess = perturb(hub, seed=0)  # every free parameter off by 20-40 %

target = PointCloudTarget.from_brep(hub.part)
fit = InverseCadOptimizer(guess, hub.bounds(), hub.free).fit_points(target, restarts=8)

part = compile_to_brep(fit.node, "hub.step")
print(compare_breps(part, hub.part))

# Trees can also be written directly.
tube = CylinderSDF((0, 0, 0), 10, 20) - CylinderSDF((0, 0, 0), 6, 30)
ev = tube.evaluate([[8.0, 0.0, 0.0]])  # ev.phi, ev.dphi_dx, ev.dphi_dp
```

## Method

**Fields.** Box, capped cylinder, sphere and torus are exact signed distances with a centre, sizes
and, except for the sphere, an optional axis-angle rotation. Booleans use
`smin_k(a, b) = -log(exp(-k a) + exp(-k b)) / k` or a compactly supported quadratic blend. Both stay
within `ln(2)/k` of the exact minimum. The blend weights are convex, so every tree is 1-Lipschitz
and sphere tracing its zero set is safe at any `k`.

**Point-cloud loss.** Surface samples contribute `phi^2`. Volume samples with signed distance `d`
are penalised only if `phi` has the wrong sign or exceeds `|d|`. A min/max tree is a bound on the
distance and not the distance itself, so regressing on `d` would be biased; this form is zero at
the true parameters.

**Image loss.** Each ray contributes a cross-entropy on `sigmoid(-alpha min_t phi)`. The derivative
of the minimum follows from the envelope theorem; where the minimum lies on a crease of the field,
the one-sided derivatives are combined with the convex weight that cancels the slope along the ray.
The depth residual is differentiated with the implicit function theorem. A third term evaluates
`phi^2` at the back-projected depth pixels, because the depth residual alone cannot move a misplaced
hole towards the observed one.

**Optimisation.** L-BFGS-B runs through `k = 0.5, 2, 8, 32` per mm. If the final data loss is above
a threshold, the fit restarts from a jittered copy of the initial guess; the true parameters are
never consulted. Union operands must overlap by 1 mm, which prevents invisible gaps between bodies.
With depth images, the optimiser first fits the surface and free-space points implied by the images
and then refines with the image loss.

Primitives satisfy the Eikonal equation identically, so no Eikonal penalty is used.

## Results

`python benchmarks/run_benchmarks.py` reproduces everything below in about 130 s on 8 worker
processes with one BLAS thread each. The ground truth is modelled separately in `build123d`, and
IoU is computed with exact B-Rep booleans.

### Point clouds, seed 0

Every free size is off by 20-40 %, and hole centres are off by 0.8-1.6 radii per axis.

| Assembly | Free parameters | IoU before | IoU after | Chamfer (mm) | Time (s) | Attempts |
|---|---:|---:|---:|---:|---:|---:|
| Mounting plate, 4 holes | 18 | 0.354 | 0.99998 | 0.0001 | 1.55 | 1 |
| Flanged hub | 13 | 0.324 | 0.99987 | 0.0004 | 0.60 | 1 |
| Stepped block, transverse bore | 15 | 0.392 | 0.99996 | 0.0002 | 8.63 | 6 |
| L-bracket | 15 | 0.400 | 0.99990 | 0.0003 | 1.21 | 1 |
| Dual-boss manifold | 22 | 0.335 | 0.99996 | 0.0002 | 1.56 | 1 |

Every result is one valid solid. Parameters are recovered to better than 0.001 mm RMS in the
directions that affect the solid, except for the L-bracket: there the fit finds a different split of
the shared corner between foot and wall that describes the same solid.

### Gradient-free baselines

Same loss, same start, value-only evaluations, 20 s limit and no restarts. Each method ran with the
continuation schedule and with `k = 32` only; the table shows whichever gave the higher IoU.

| Assembly | L-BFGS-B | Powell | Nelder-Mead |
|---|---:|---:|---:|
| Mounting plate | 0.99998 in 1.6 s | 0.587 in 4.3 s | 0.962 in 20.0 s |
| Flanged hub | 0.99987 in 0.6 s | 0.99987 in 5.1 s | 0.99987 in 13.7 s |
| Stepped block | 0.99996 in 8.6 s | 0.99977 in 20.0 s | 0.99983 in 11.3 s |
| L-bracket | 0.99990 in 1.2 s | 0.99994 in 15.0 s | 0.945 in 20.0 s |
| Dual-boss manifold | 0.99996 in 1.6 s | 0.983 in 20.0 s | 0.744 in 20.0 s |

Gradient-free search can reach the same accuracy on the smaller problems. The gradient mainly buys
time there, and reliability on the larger ones.

### Robustness

Fraction of 20 random starts per assembly that reach IoU above 0.97.

| Assembly | `k = 32` only | Continuation | Continuation, up to 8 restarts | Median time (s) |
|---|---:|---:|---:|---:|
| Mounting plate | 0.70 | 1.00 | 1.00 | 1.4 |
| Flanged hub | 0.65 | 0.85 | 1.00 | 0.7 |
| Stepped block | 0.75 | 0.85 | 1.00 | 1.2 |
| L-bracket | 0.75 | 0.85 | 1.00 | 1.2 |
| Dual-boss manifold | 0.65 | 0.80 | 1.00 | 1.7 |

### Six 48 x 48 views of the flanged hub

The images are ray cast from the B-Rep tessellation, not rendered by this package. The initial IoU
is 0.324 and one pixel covers 1.75 mm.

| Data | IoU, points phase | IoU, final | Chamfer (mm) | Time (s) |
|---|---:|---:|---:|---:|
| Silhouette and depth | 0.99980 | 0.99913 | 0.0027 | 5.3 |
| Same, depth noise 0.2 mm RMS | 0.99778 | 0.99794 | 0.0064 | 34.7 |
| Silhouette only | - | 0.94826 | 0.1629 | 57.9 |

With clean depth the back-projected points already determine the shape, and the image refinement
costs a little accuracy. The image loss is what makes the silhouette-only case possible, where the
error is limited by the pixel size.

## Limitations

- The tree topology is given. Only its parameters are optimised.
- The length of a through cutter does not affect the solid, so it is fixed in advance.
- Volume samples must cover the region occupied by an oversized initial guess.
- The image loss is not differentiable where a ray switches between hit and miss in the depth term.
- The assemblies are synthetic and the point clouds are noise-free.

## Tests

```
ruff check .
pytest -v
```

The tests compare every primitive, boolean and nested tree, and all three image loss terms, with
central finite differences (maximum absolute error below 1e-5). They also cover the Eikonal
property, the renderer against analytic and mesh ray casting, and both inverse pipelines through to
STEP.

## License

MIT, Davin Kaufmann
