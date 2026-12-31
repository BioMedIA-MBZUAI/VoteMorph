"""A one-page visual report of a registration (HTML with embedded figures)."""
import base64
import io
import json
from html import escape

import numpy as np

from .api import _array


def _figure(result, fixed, moving):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as error:
        raise ImportError("The report needs matplotlib: pip install 'votemorph[report]'") from error
    shape = result.warped.shape
    cuts = [s // 2 for s in shape]
    rows = [("Fixed", fixed), ("Moving", moving), ("Warped moving", result.warped)]
    rows = [(name, volume) for name, volume in rows if volume is not None]
    if fixed is not None:
        rows.append(("|Fixed - warped|", None))
    rows += [("Deformation grid", "grid"), ("Jacobian determinant", "jac")]
    fig, axes = plt.subplots(len(rows), 3, figsize=(10, 3.2 * len(rows)), squeeze=False)

    def cut(volume, axis):
        return np.rot90(np.take(volume, cuts[axis], axis))

    def scale(volume):
        return volume / max(float(np.percentile(volume, 99.5)), 1e-6)
    for r, (name, volume) in enumerate(rows):
        for axis in range(3):
            ax = axes[r, axis]
            ax.set_xticks([]), ax.set_yticks([])
            if isinstance(volume, str) and volume == "jac":
                im = ax.imshow(cut(result.jacobian, axis), cmap="RdBu_r", vmin=0, vmax=2)
                ax.contour(cut(result.jacobian, axis) <= 0, levels=[0.5], colors="k", linewidths=0.6)
                if axis == 2:
                    fig.colorbar(im, ax=ax, fraction=0.046)
            elif isinstance(volume, str):
                others = [a for a in range(3) if a != axis]
                u, v = (cut(result.displacement[a], axis) for a in others)
                h, w = u.shape
                yy, xx = np.mgrid[0:h, 0:w]
                step = max(h, w) // 40 or 1
                # In-plane displacement drawn on the rotated slice (direction is indicative only).
                ax.plot((xx + v)[::step].T, (yy - u)[::step].T, color="#2a6fb0", lw=0.4)
                ax.plot((xx + v)[:, ::step], (yy - u)[:, ::step], color="#2a6fb0", lw=0.4)
                ax.set_xlim(0, w), ax.set_ylim(h, 0), ax.set_aspect("equal")
            elif volume is None:
                ax.imshow(np.abs(cut(scale(fixed), axis) - cut(scale(result.warped), axis)), cmap="magma", vmin=0, vmax=0.6)
            else:
                ax.imshow(cut(scale(volume), axis), cmap="gray", vmin=0, vmax=1)
            if axis == 0:
                ax.set_ylabel(name, fontsize=11)
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=110)
    plt.close(fig)
    return base64.b64encode(buffer.getvalue()).decode()


def write_report(result, path, fixed=None, moving=None):
    fixed = None if fixed is None else _array(fixed)
    moving = None if moving is None else _array(moving)
    summary = result.summary()
    per_label = summary.pop("dice_per_label", None)
    rows = "".join(f"<tr><th>{escape(str(k))}</th><td>{escape(f'{v:.4f}' if isinstance(v, float) else str(v))}</td></tr>"
                   for k, v in summary.items())
    labels = "" if not per_label else "<h2>Dice per label</h2><pre>" + escape(json.dumps(per_label, indent=1)) + "</pre>"
    html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>VoteMorph registration report</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1000px;margin:2em auto;color:#222}}
table{{border-collapse:collapse}}th,td{{text-align:left;padding:4px 14px;border-bottom:1px solid #ddd}}
img{{max-width:100%}}</style></head><body>
<h1>VoteMorph registration report</h1>
<table>{rows}</table>
<p>Folding: percentage of voxels with a non-positive Jacobian determinant. Black contours on the Jacobian maps mark folded voxels.</p>
<img src="data:image/png;base64,{_figure(result, fixed, moving)}" alt="registration figure">
{labels}</body></html>"""
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(html)
    return path
