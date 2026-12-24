"""Build ``figures/diffcsg_inverse_cad.png`` from ``benchmarks/results.json``."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from diffcsg.assemblies import ASSEMBLIES, build_assembly, perturb
from diffcsg.renderer import Camera, camera_rig, render_views

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
RAMP = {0.5: "#84b9f3", 2.0: "#338ced", 8.0: "#1b64be", 32.0: "#0e3d7e"}
LABELS = {
    "mounting_plate": "Mounting\nplate",
    "flanged_hub": "Flanged\nhub",
    "stepped_block": "Stepped\nblock",
    "l_bracket": "L-bracket",
    "dual_boss_manifold": "Dual-boss\nmanifold",
}
CURVE_ASSEMBLY = "dual_boss_manifold"
SLICE_ASSEMBLY = "flanged_hub"


def _panel_title(fig, spec, letter, text):
    ax = fig.add_subplot(spec)
    ax.axis("off")
    ax.set_title(f"({letter}) {text}", loc="left", fontsize=11, color=INK, pad=20)


def _image(ax, view, tint, rows=slice(None)):
    mask = view.mask[rows]
    shade = np.where(mask, view.shaded[rows], 1.0)[..., None]
    colour = np.array(matplotlib.colors.to_rgb(tint))
    rgb = np.where(mask[..., None], 0.12 + 0.88 * shade * colour, 1.0)
    ax.imshow(np.clip(rgb, 0, 1), interpolation="antialiased")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def _clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def panel_shapes(fig, spec, results):
    _panel_title(fig, spec, "a", "Point-cloud recovery (rows 1-3) and six-view recovery (row 4)")
    outer = spec.subgridspec(2, 1, height_ratios=[3, 0.95], hspace=0.06)
    grid = outer[0].subgridspec(3, 5, hspace=0.02, wspace=0.02)
    for col, name in enumerate(ASSEMBLIES):
        asm = build_assembly(name)
        box = asm.part.bounding_box()
        lo, hi = np.array(tuple(box.min)), np.array(tuple(box.max))
        cam = Camera("iso", (0.9, -1.2, 0.95), tuple((lo + hi) / 2), 54.0, 340)
        window = slice(42, -42)
        thetas = [
            (perturb(asm, 0).params, "#f7b48f", "Initial"),
            (np.array(results["recovery"][name]["theta"]), "#8fbff5", "Recovered"),
            (asm.node.params, "#cfcfcf", "Truth"),
        ]
        for row, (theta, tint, label) in enumerate(thetas):
            ax = fig.add_subplot(grid[row, col])
            _image(ax, render_views(asm.node, [cam], theta=theta)[0], tint, window)
            if col == 0:
                ax.set_ylabel(label, fontsize=9, color=INK)
            if row == 0:
                ax.set_title(LABELS[name].replace("\n", " "), fontsize=8, color=MUTED, pad=1)
    strip = outer[1].subgridspec(1, 6, wspace=0.02)
    asm = build_assembly("flanged_hub")
    theta = np.array(results["views"]["silhouette_depth"]["theta"])
    cams = camera_rig((0.0, 0.0, 16.0), 34.0, 200)
    for i, view in enumerate(render_views(asm.node, cams, theta=theta)):
        ax = fig.add_subplot(strip[i])
        _image(ax, view, "#8fbff5")
        ax.set_xlabel(view.camera.name.replace("_", " "), fontsize=8, color=MUTED, labelpad=1)
        if i == 0:
            ax.set_ylabel("6 views", fontsize=9, color=INK)


def panel_convergence(ax, results):
    runs = {
        "L-BFGS-B, analytical gradient": (results["recovery"][CURVE_ASSEMBLY], BLUE, "-"),
        "Powell": (results["baselines"][CURVE_ASSEMBLY]["Powell"], ORANGE, "--"),
        "Nelder-Mead": (results["baselines"][CURVE_ASSEMBLY]["Nelder-Mead"], AQUA, "-."),
    }
    for label, (run, colour, style) in runs.items():
        t, r = np.array(run["history"]).T
        ax.plot(np.maximum(t, 1e-2), r, style, color=colour, lw=2, label=label)
        ax.plot(t[-1], r[-1], "o", color=colour, ms=7, mec="white", mew=1.5)
        ax.annotate(
            f"{r[-1]:.2g} mm",
            (t[-1], r[-1]),
            xytext=(0, -15),
            textcoords="offset points",
            fontsize=8,
            color=INK,
            ha="center",
        )
    ax.set(xscale="log", yscale="log", ylim=(1e-4, 10))
    ax.set_xlabel("Wall time (s)", color=INK, fontsize=9)
    ax.set_ylabel("Best RMS residual at k = 32 (mm)", color=INK, fontsize=9)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_title("(b) Convergence, dual-boss manifold", loc="left", fontsize=11, color=INK)
    _clean(ax)


def panel_iou(ax, results):
    rows = [(LABELS[n], r) for n, r in results["recovery"].items()]
    rows += [
        ("Hub, 6 views\n+ depth", results["views"]["silhouette_depth"]),
        ("Hub, 6 views\nsilhouette", results["views"]["silhouette_only"]),
    ]
    x = np.arange(len(rows), dtype=float)
    x[5:] += 0.5
    for offset, key, colour, label in (
        (-0.2, "iou_initial", ORANGE, "Initial guess"),
        (0.2, "iou", BLUE, "Recovered"),
    ):
        values = [r[key] for _, r in rows]
        ax.bar(x + offset, values, 0.37, color=colour, label=label)
        for xi, v in zip(x + offset, values, strict=True):
            text = f"{np.floor(v * 1000) / 1000:.3f}"
            ax.text(xi, v + 0.012, text, ha="center", fontsize=7, color=INK)
    ax.axvline(4.75, color=GRID, lw=1)
    ax.set_xticks(x, [label for label, _ in rows], fontsize=7.5)
    ax.set_ylim(0, 1.18)
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.set_ylabel("B-Rep volumetric IoU", color=INK, fontsize=9)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, ncols=2, loc="upper left")
    ax.set_title("(c) Compiled B-Rep against ground truth", loc="left", fontsize=11, color=INK)
    _clean(ax)


def panel_continuation(ax, results):
    asm = build_assembly(SLICE_ASSEMBLY)
    x, z = np.meshgrid(np.linspace(-46, 46, 921), np.linspace(-8, 42, 501))
    X = np.stack([x.ravel(), np.zeros(x.size), z.ravel()], axis=1)

    def field(theta, k):
        return asm.node.value(X, np.asarray(theta), k).reshape(x.shape)

    truth = field(asm.node.params, np.inf)
    stages = results["recovery"][SLICE_ASSEMBLY]["stages"]
    ax.contourf(x, z, truth, levels=[-1e9, 0], colors=["#e9e9e9"])
    start = field(perturb(asm, 0).params, np.inf)
    ax.contour(x, z, start, levels=[0], colors=[ORANGE], linewidths=1.5, linestyles="--")
    handles = [
        Patch(color="#e9e9e9", label="Truth"),
        Line2D([], [], color=ORANGE, ls="--", lw=1.5, label="Initial"),
    ]
    for key, theta in stages.items():
        k = float(key)
        ax.contour(x, z, field(theta, k), levels=[0], colors=[RAMP[k]], linewidths=1.6)
        handles.append(Line2D([], [], color=RAMP[k], lw=1.6, label=f"k = {k:g} / mm"))
    ax.set_aspect("equal")
    # Magnified inner fillet between hub and flange.
    inset = ax.inset_axes([-7.5, 9.5, 15, 15], transform=ax.transData)
    inset.contourf(x, z, truth, levels=[-1e9, 0], colors=["#e9e9e9"])
    for key, theta in stages.items():
        inset.contour(x, z, field(theta, float(key)), [0], colors=[RAMP[float(key)]], linewidths=2)
    inset.set(xlim=(15, 20), ylim=(7, 12), xticks=[], yticks=[])
    ax.indicate_inset_zoom(inset, edgecolor=MUTED)
    ax.set_xlabel("x (mm)", color=INK, fontsize=9)
    ax.set_ylabel("z (mm)", color=INK, fontsize=9)
    ax.legend(handles=handles, frameon=False, fontsize=8, ncols=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.16))  # fmt: skip
    ax.set_title(
        "(d) Zero set after each sharpness stage, hub section", loc="left", fontsize=11, color=INK
    )
    _clean(ax)


def make_figure(results: dict, path: Path) -> None:
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(15, 11.5), facecolor="white")
    grid = fig.add_gridspec(2, 2, width_ratios=[1.12, 1], hspace=0.2, wspace=0.14,
                            left=0.045, right=0.985, top=0.955, bottom=0.075)  # fmt: skip
    panel_shapes(fig, grid[0, 0], results)
    panel_convergence(fig.add_subplot(grid[0, 1]), results)
    panel_iou(fig.add_subplot(grid[1, 0]), results)
    panel_continuation(fig.add_subplot(grid[1, 1]), results)
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    data = json.loads((root / "benchmarks" / "results.json").read_text(encoding="utf-8"))
    make_figure(data, root / "figures" / "diffcsg_inverse_cad.png")
