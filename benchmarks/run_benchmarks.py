"""Reproduce every number and the figure in the README.

    python benchmarks/run_benchmarks.py

All fits use the same perturbation seed (0) for the headline tables; the robustness table
covers seeds 0-19. Workers are pinned to one BLAS thread so timings are comparable.
"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import json
import platform
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import scipy
import trimesh

from diffcsg.assemblies import ASSEMBLIES, build_assembly, perturb
from diffcsg.compiler import CompileError, brep_iou, brep_to_mesh, compare_breps, compile_to_brep
from diffcsg.optimizer import InverseCadOptimizer, PointCloudTarget, point_cloud_loss_and_grad
from diffcsg.renderer import MultiViewTarget, camera_rig

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmarks"
WEBGL_COPY = ROOT.parent / "brepbench" / "docs" / "data"

SEED = 0
RESTARTS = 8
N_ROBUST = 20
BASELINE_SECONDS = 20.0
COLD = (32.0,)
CONTINUATION = (0.5, 2.0, 8.0, 32.0)
VIEW_ASSEMBLY = "flanged_hub"
VIEW_CENTRE, VIEW_EXTENT, VIEW_RES = (0.0, 0.0, 16.0), 42.0, 48
SUCCESS_IOU = 0.97


def loose_iou(node, truth) -> float:
    """IoU of a tree that may compile to several solids or to nothing."""
    try:
        return brep_iou(compile_to_brep(node, require_single_solid=False), truth)
    except CompileError:
        return 0.0


def identifiable_rmse(asm, theta) -> float:
    """RMS parameter error in the subspace that moves the true surface.

    Parameters such as the hidden end of a boss inside the body have no effect on the solid.
    The projection onto the row space of ``dphi/dtheta`` at true surface points removes them.
    """
    points, _ = trimesh.sample.sample_surface(brep_to_mesh(asm.part), 4000, seed=1)
    J = asm.node.evaluate(np.asarray(points), k=np.inf).dphi_dp[:, asm.free]
    _, s, vt = np.linalg.svd(J, full_matrices=False)
    basis = vt[s > 1e-3 * s[0]]
    error = basis @ (theta - asm.node.params)[asm.free]
    return float(np.sqrt(np.mean(error**2)))


def fit(asm, target, seed, **options):
    schedule = options.pop("schedule", CONTINUATION)
    optimizer = InverseCadOptimizer(perturb(asm, seed), asm.bounds(), asm.free, schedule)
    return optimizer.fit_points(target, truth=asm.node.params, **options)


def summary(asm, result, step=None) -> dict:
    row = {
        "iou_initial": loose_iou(perturb(asm, SEED), asm.part),
        "seconds": result.seconds,
        "evaluations": result.evaluations,
        "attempts": result.attempts,
        "loss": result.loss,
        "identifiable_rmse_mm": identifiable_rmse(asm, result.theta),
        "theta": result.theta.tolist(),
    }
    part = compile_to_brep(result.node, step)
    report = compare_breps(part, asm.part)
    return row | {
        "iou": report.iou,
        "chamfer_mm": report.chamfer,
        "is_valid": report.is_valid,
        "num_solids": report.num_solids,
        "volume_mm3": report.volume,
    }


def sharp_history(asm, target, result) -> list[list[float]]:
    """``[seconds, best RMS residual so far]`` with every iterate scored at k = 32."""
    rows, best = [], np.inf
    for e in result.trace:
        loss, _ = point_cloud_loss_and_grad(asm.node, target, theta=e.theta, k=32.0, grad=False)
        value = float(np.sqrt(loss))
        if value < 0.99 * best or e is result.trace[-1]:
            best = min(best, value)
            rows.append([round(e.seconds, 4), best])
    return rows


# ---------------------------------------------------------------------------- jobs


def job_recover(name):
    asm = build_assembly(name)
    target = PointCloudTarget.from_brep(asm.part)
    result = fit(asm, target, SEED, restarts=RESTARTS)
    row = summary(asm, result, OUT / "step" / f"{name}.step")
    stages = {}
    for e in result.trace:
        stages.setdefault(e.attempt, {})[e.k] = e.theta.tolist()
    row["n_free"] = int(asm.free.sum())
    row["history"] = sharp_history(asm, target, result)
    row["stages"] = {str(k): v for k, v in stages[result.attempts - 1].items()}
    return row


def job_baseline(name, method, schedule):
    asm = build_assembly(name)
    target = PointCloudTarget.from_brep(asm.part)
    result = fit(
        asm,
        target,
        SEED,
        method=method,
        schedule=schedule,
        max_seconds=BASELINE_SECONDS,
        max_iter=10**6,
    )
    return {
        "method": method,
        "schedule": list(schedule),
        "seconds": result.seconds,
        "evaluations": result.evaluations,
        "loss": result.loss,
        "iou": loose_iou(result.node, asm.part),
        "identifiable_rmse_mm": identifiable_rmse(asm, result.theta),
        "history": sharp_history(asm, target, result),
    }


def job_robust(name, seeds):
    asm = build_assembly(name)
    target = PointCloudTarget.from_brep(asm.part)
    rows = []
    for seed in seeds:
        full = fit(asm, target, seed, restarts=RESTARTS)
        single = full if full.attempts == 1 else fit(asm, target, seed)
        cold = fit(asm, target, seed, schedule=COLD)
        rows.append(
            {
                "seed": seed,
                "iou_initial": loose_iou(perturb(asm, seed), asm.part),
                "iou_restarts": loose_iou(full.node, asm.part),
                "iou_single": loose_iou(single.node, asm.part),
                "iou_cold": loose_iou(cold.node, asm.part),
                "attempts": full.attempts,
                "seconds": full.seconds,
            }
        )
    return rows


def job_views(mode):
    asm = build_assembly(VIEW_ASSEMBLY)
    cams = camera_rig(VIEW_CENTRE, VIEW_EXTENT, VIEW_RES)
    target = MultiViewTarget.from_brep(asm.part, cams)
    options = {"restarts": RESTARTS, "truth": asm.node.params}
    if mode == "silhouette_only":
        target = replace(target, depth=np.full_like(target.depth, np.nan))
        # Without depth there are no surface points to warm start from. The coarse occupancy
        # sharpness is kept low because the data only resolve about one pixel.
        options = {"warm_start": False, "alphas": (0.5, 1.0, 2.0, 4.0), "truth": asm.node.params}
    elif mode == "noisy_depth":
        sigma = 0.2
        noise = np.random.default_rng(1).normal(0.0, sigma, target.depth.size)
        target = replace(target, depth=target.depth + noise)
        options["accept_loss"] = 4.0 * sigma**2
    optimizer = InverseCadOptimizer(perturb(asm, SEED), asm.bounds(), asm.free)
    result = optimizer.fit_views(target, **options)
    row = summary(asm, result, OUT / "step" / f"views_{mode}.step")
    warm = [e for e in result.trace if e.phase == "points"]
    if warm and mode != "silhouette_only":
        row["iou_warm_start"] = loose_iou(asm.node.with_params(warm[-1].theta), asm.part)
    return row


# ---------------------------------------------------------------------------- output


def export_webgl(name: str, row: dict) -> None:
    asm = build_assembly(name)
    part = compile_to_brep(asm.node.with_params(np.array(row["theta"])))
    mesh = brep_to_mesh(part, 0.05, 0.2)
    mesh = trimesh.Trimesh(*trimesh.remesh.subdivide_to_size(mesh.vertices, mesh.faces, 12.0))
    mesh.merge_vertices()
    _, distance, _ = trimesh.proximity.closest_point(brep_to_mesh(asm.part), mesh.vertices)
    data = {
        "vertices": np.round(mesh.vertices, 4).tolist(),
        "faces": mesh.faces.tolist(),
        "scalar": np.round(distance, 5).tolist(),
        "scalar_name": "Distance to ground-truth surface (mm)",
        "meta": {
            "V": len(mesh.vertices),
            "F": len(mesh.faces),
            "assembly": name,
            "iou_initial": round(row["iou_initial"], 4),
            "iou": round(row["iou"], 6),
            "chamfer_mm": round(row["chamfer_mm"], 6),
        },
    }
    path = OUT / "diffcsg_recovered_brep.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    if WEBGL_COPY.is_dir():
        shutil.copy(path, WEBGL_COPY / path.name)


def print_tables(results: dict) -> None:
    print("\nassembly              free  IoU before  IoU after  Chamfer    RMSE       time  tries")
    for name, r in results["recovery"].items():
        print(
            f"{name:20s} {r['n_free']:5d} {r['iou_initial']:11.3f} {r['iou']:10.5f}"
            f" {r['chamfer_mm']:8.4f} {r['identifiable_rmse_mm']:8.4f} {r['seconds']:9.2f}s"
            f" {r['attempts']:5d}"
        )
    print("\nbaseline (best of two schedules)   IoU     RMSE     evaluations  time")
    for name, methods in results["baselines"].items():
        for method, r in methods.items():
            print(
                f"{name:20s} {method:12s} {r['iou']:7.3f} {r['identifiable_rmse_mm']:8.3f}"
                f" {r['evaluations']:12d} {r['seconds']:6.1f}s"
            )
    print(f"\nrobustness: IoU > {SUCCESS_IOU} over {N_ROBUST} seeds")
    for name, r in results["robustness"].items():
        print(
            f"{name:20s} cold {r['success_cold']:.2f}  continuation {r['success_single']:.2f}"
            f"  with restarts {r['success_restarts']:.2f}  median {r['median_seconds']:.1f}s"
        )
    print("\nviews                IoU before  warm start   IoU after  Chamfer     time")
    for mode, r in results["views"].items():
        warm = f"{r['iou_warm_start']:.5f}" if "iou_warm_start" in r else "-"
        print(
            f"{mode:20s} {r['iou_initial']:10.3f} {warm:>11s} {r['iou']:11.5f}"
            f" {r['chamfer_mm']:8.4f} {r['seconds']:7.1f}s"
        )


def main() -> None:
    start = time.perf_counter()
    workers = max(1, min(8, (os.cpu_count() or 2) // 2))
    modes = ("silhouette_only", "silhouette_depth", "noisy_depth")
    with ProcessPoolExecutor(workers) as pool:
        views = {m: pool.submit(job_views, m) for m in modes}
        recovery = {n: pool.submit(job_recover, n) for n in ASSEMBLIES}
        baselines = {
            n: {
                m: [pool.submit(job_baseline, n, m, s) for s in (CONTINUATION, COLD)]
                for m in ("Powell", "Nelder-Mead")
            }
            for n in ASSEMBLIES
        }
        chunks = np.array_split(np.arange(N_ROBUST), 4)
        robust = {
            n: [pool.submit(job_robust, n, [int(i) for i in c]) for c in chunks] for n in ASSEMBLIES
        }
        results = {
            "environment": {
                "python": platform.python_version(),
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "workers": workers,
            },
            "recovery": {n: f.result() for n, f in recovery.items()},
            "baselines": {
                n: {
                    m: max((f.result() for f in fs), key=lambda r: r["iou"])
                    for m, fs in methods.items()
                }
                for n, methods in baselines.items()
            },
            "views": {m: f.result() for m, f in views.items()},
            "robustness": {},
        }
        for n, futures in robust.items():
            rows = [row for f in futures for row in f.result()]

            def rate(key, rows=rows):
                return float(np.mean([r[key] > SUCCESS_IOU for r in rows]))

            results["robustness"][n] = {
                "success_cold": rate("iou_cold"),
                "success_single": rate("iou_single"),
                "success_restarts": rate("iou_restarts"),
                "median_seconds": float(np.median([r["seconds"] for r in rows])),
                "max_seconds": float(np.max([r["seconds"] for r in rows])),
                "runs": rows,
            }
    results["environment"]["total_seconds"] = time.perf_counter() - start
    OUT.mkdir(exist_ok=True)
    (OUT / "results.json").write_text(
        json.dumps(results, indent=1, allow_nan=False), encoding="utf-8"
    )
    export_webgl("dual_boss_manifold", results["recovery"]["dual_boss_manifold"])
    print_tables(results)
    print(f"\ntotal {results['environment']['total_seconds']:.0f}s")

    from make_figure import make_figure

    make_figure(results, ROOT / "figures" / "diffcsg_inverse_cad.png")


if __name__ == "__main__":
    main()
