"""
Closer-VLA architecture figure (vector PDF / SVG and a PNG preview).

    python scripts/figures/architecture.py --out_dir docs/figures
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Nimbus Sans", "Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
})

# muted, print-safe palette: one hue per expert
C = {
    "vlm": "#4C72B0", "magnify": "#DD8452", "phase": "#8172B3", "proprio": "#55A868", "action": "#C44E52",
    "frozen": "#8C8C8C", "ink": "#222222", "soft": "#F4F4F4", "line": "#555555",
}
W, H = 236, 104  # drawing units; figure is W x H scaled to 7.2 in wide


def tint(hex_color, a):
    """mix a color with white (a = 0 white, 1 full)"""
    c = np.array(matplotlib.colors.to_rgb(hex_color))
    return tuple(1 - a * (1 - c))


def box(ax, x, y, w, h, text="", fc="white", ec=C["ink"], lw=0.8, fs=6.5, bold=False, ls="-", r=1.2, color=None,
        z=2, va="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw,
                                ls=ls, zorder=z))
    if text:
        ax.text(x + w / 2, y + h / 2 if va == "center" else y + h - 1.6, text, ha="center", va=va, fontsize=fs,
                fontweight="bold" if bold else "normal", color=color or C["ink"], zorder=z + 1, linespacing=1.15)


def arrow(ax, p0, p1, color=C["line"], lw=0.8, style="-|>", ls="-", cs="arc3,rad=0", z=4, ms=6):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, lw=lw, color=color, ls=ls,
                                 connectionstyle=cs, zorder=z, shrinkA=0, shrinkB=0))


def poly(ax, pts, color=C["line"], lw=0.8, ls="-", head=True, z=4):
    """polyline with an arrow head on the last segment"""
    for a, b in zip(pts[:-2], pts[1:-1]):
        ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="butt")
    arrow(ax, pts[-2], pts[-1], color=color, lw=lw, ls=ls, z=z, style="-|>" if head else "-")


def tokens(ax, x, y, n, color, w=2.6, h=2.6, gap=0.7, hatch=None):
    for i in range(n):
        ax.add_patch(Rectangle((x + i * (w + gap), y), w, h, fc=tint(color, 0.55), ec=color, lw=0.5, zorder=3,
                               hatch=hatch))
    return x + n * (w + gap) - gap


def image(ax, img, x, y, s, ec=C["ink"]):
    ax.imshow(np.asarray(img), extent=(x, x + s, y, y + s), zorder=3, interpolation="bilinear")
    ax.add_patch(Rectangle((x, y), s, s, fc="none", ec=ec, lw=0.6, zorder=4))


def load_example(frame, point, window=0.3, up=224):
    img = Image.open(frame).convert("RGB")
    s = img.width
    cx, cy = (min(max(v, window / 2), 1 - window / 2) for v in point)
    x0, y0 = round((cx - window / 2) * s), round((cy - window / 2) * s)
    crop = img.crop((x0, y0, x0 + round(window * s), y0 + round(window * s))).resize((up, up), Image.BICUBIC)
    return img, crop, (cx - window / 2, cy - window / 2, window)


def draw(img, crop, win, point, out_dir):
    fig = plt.figure(figsize=(7.2, 7.2 * H / W))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.set_aspect("equal")
    ax.axis("off")

    # ---------------- inputs (left column) ----------------
    box(ax, 3, 89, 28, 11, "\u201cpick up the ketchup and\nplace it in the basket\u201d", fc=C["soft"], ec="#999",
        fs=5.6, r=1.0)
    ax.text(17, 87.6, "instruction $\\ell$", ha="center", va="top", fontsize=6.2)
    ix, iy, isz = 3, 56, 28
    image(ax, img, ix, iy, isz)
    wx, wy, ws = win  # crop window and MolmoPoint point drawn on the observation
    ax.add_patch(Rectangle((ix + wx * isz, iy + (1 - wy - ws) * isz), ws * isz, ws * isz, fc="none",
                           ec=C["magnify"], lw=0.9, ls=(0, (2, 1)), zorder=5))
    ax.plot(ix + point[0] * isz, iy + (1 - point[1]) * isz, "o", ms=2.8, mfc=C["magnify"], mec="white", mew=0.5,
            zorder=6)
    ax.text(ix + isz / 2, iy - 1.4, "observation $o_t$", ha="center", va="top", fontsize=6.2)

    # ---------------- target localization (top band) ----------------
    tx0, tx1, ty0, ty1 = 37, 150, 66, 102
    box(ax, tx0, ty0, tx1 - tx0, ty1 - ty0, fc="#FBFBFB", ec=C["frozen"], ls=(0, (3, 2)), lw=0.7, r=2, z=1)
    ax.text(tx0 + 1.5, ty1 - 1.4, "Place-target localization (frozen, no depth)", ha="left", va="top", fontsize=6.3,
            fontweight="bold", color="#555")
    box(ax, 40, 79, 26, 11, "Target parser\nfinal place target\n(robot-frame L/R)", fc="white", ec=C["frozen"],
        fs=5.6)
    box(ax, 72, 79, 24, 11, "MolmoPoint-8B\npoint $p=(u,v)$", fc="white", ec=C["frozen"], fs=5.9)
    box(ax, 102, 79, 24, 11, "Crop window\n+ upscaling\n(bilinear / SR)", fc=tint(C["magnify"], 0.12),
        ec=C["magnify"], fs=5.6)
    arrow(ax, (66, 84.5), (72, 84.5))
    arrow(ax, (96, 84.5), (102, 84.5))
    ax.text(69, 91.0, "\u201cthe basket\u201d", ha="center", va="bottom", fontsize=5.4, style="italic", color="#444")
    ax.text(99, 85.5, "$p$", ha="center", va="bottom", fontsize=6, color="#444")
    cx_, cy_, cs_ = 132, 77, 15  # crop thumbnail
    image(ax, crop, cx_, cy_, cs_, ec=C["magnify"])
    ax.text(cx_ + cs_ / 2, cy_ + cs_ + 0.8, "crop $c_t$", ha="center", va="bottom", fontsize=6.0)
    arrow(ax, (126, 84.5), (cx_, 84.5))
    poly(ax, [(31, 94.5), (53, 94.5), (53, 90)])  # instruction -> parser
    poly(ax, [(31, 75.5), (84, 75.5), (84, 79)])  # image -> MolmoPoint (under the parser)
    ax.text(40, 70.2, "window $b_t$: box 0.2 around $p$ + margin = 0.3 of the image side", ha="left",
            va="center", fontsize=5.0, color="#555")

    # ---------------- encoders and low-dim inputs ----------------
    box(ax, 40, 51, 30, 8, "SigLIP + projector", fc=tint(C["vlm"], 0.12), ec=C["vlm"], fs=6.0)
    box(ax, 77, 51, 30, 8, "SigLIP + proj. (shared)\n+ Linear($b_t$)", fc=tint(C["magnify"], 0.12),
        ec=C["magnify"], fs=5.5)
    box(ax, 120, 51, 18, 8, "proprio. $q_t$", fc=tint(C["proprio"], 0.18), ec=C["proprio"], fs=5.8)
    box(ax, 141, 51, 24, 8, "noisy actions\n$A_t^{\\tau}$, time $\\tau$", fc=tint(C["action"], 0.15),
        ec=C["action"], fs=5.5)
    poly(ax, [(31, 62), (35.5, 62), (35.5, 55), (40, 55)])  # image -> SigLIP
    poly(ax, [(cx_ + cs_ / 2, cy_), (cx_ + cs_ / 2, 63), (92, 63), (92, 59)], color=C["magnify"])  # crop -> encoder
    ax.plot([70, 77], [55, 55], color=C["frozen"], lw=0.6, ls=(0, (1.5, 1.5)), zorder=2)

    # ---------------- mixture-of-experts transformer ----------------
    mx0, mx1, my0, my1 = 37, 167, 2, 44.5
    box(ax, mx0, my0, mx1 - mx0, my1 - my0, fc="white", ec=C["ink"], lw=0.9, r=2, z=1)
    ax.text(mx0 + 2.5, 7.2, "Mixture-of-experts transformer \u00d718\n(shared attention, per-expert weights)",
            ha="left", va="center", fontsize=5.9, fontweight="bold", linespacing=1.2)
    experts = [  # name, x0, width, n tokens, label, token caption
        ("vlm", 40, 36, 8, "VLM\n(Gemma 2B)", "image + text tokens"),
        ("magnify", 79, 26, 5, "Magnify\nexpert", "crop tokens"),
        ("phase", 108, 10, 1, "Phase\nexpert", "1 token"),
        ("proprio", 121, 15, 1, "Proprio.\nexpert", "$q_t$"),
        ("action", 139, 25, 4, "Action\nexpert", "$H{=}4$ steps"),
    ]
    box(ax, 39.5, 25.5, 125, 6, "hybrid block attention mask $M(g_t)$", fc="#EDEDED", ec="#AAAAAA", fs=6.0, r=1)
    centers = {}
    for name, x0, w, n, label, sub in experts:
        col = C[name]
        box(ax, x0, 34, w, 8, "", fc=tint(col, 0.10), ec=col, lw=0.6, r=1)  # input tokens
        tw = n * 2.6 + (n - 1) * 0.7
        tokens(ax, x0 + (w - tw) / 2, 37.6, n, col)
        ax.text(x0 + w / 2, 34.4, sub, ha="center", va="bottom", fontsize=4.8, color="#444")
        box(ax, x0, 12.5, w, 10, label, fc=tint(col, 0.22), ec=col, fs=5.8 if w > 12 else 5.2, bold=True, r=1)
        centers[name] = x0 + w / 2
        arrow(ax, (x0 + w / 2, 34), (x0 + w / 2, 31.5), color=col, lw=0.7, ms=4)
        arrow(ax, (x0 + w / 2, 25.5), (x0 + w / 2, 22.5), color=col, lw=0.7, ms=4)
    # token sources
    arrow(ax, (60, 51), (60, 42), color=C["vlm"])
    poly(ax, [(3, 94.5), (1.2, 94.5), (1.2, 48), (45, 48), (45, 42)], color="#888")  # instruction -> text tokens
    ax.text(23, 48.6, "text tokens", ha="center", va="bottom", fontsize=4.9, color="#666")
    arrow(ax, (centers["magnify"], 51), (centers["magnify"], 42), color=C["magnify"])
    arrow(ax, (129, 51), (centers["proprio"], 42), color=C["proprio"])
    arrow(ax, (153, 51), (centers["action"], 42), color=C["action"])

    # ---------------- heads (right) ----------------
    rx = 172
    box(ax, rx, 29, 27, 12, "Action head\nvelocity $v_\\theta$", fc=tint(C["action"], 0.15), ec=C["action"], fs=5.8)
    poly(ax, [(164, 17.5), (168.5, 17.5), (168.5, 35), (rx, 35)], color=C["action"])
    box(ax, rx + 31, 29, 30, 12, "action chunk $a_{t:t+H}$\n$\\mathcal{L}_{\\mathrm{FM}}$ (flow matching)",
        fc="white", ec=C["action"], fs=5.4)
    arrow(ax, (rx + 27, 35), (rx + 31, 35), color=C["action"])

    box(ax, rx, 8, 27, 13, "Phase head\nLinear \u2192 {coarse, fine}\n$\\mathcal{L}_{\\phi}$ = CE \u00d7 0.1",
        fc=tint(C["phase"], 0.15), ec=C["phase"], fs=5.4)
    poly(ax, [(centers["phase"], 12.5), (centers["phase"], 5.5), (169.5, 5.5), (169.5, 14.5), (rx, 14.5)],
         color=C["phase"])
    box(ax, rx + 31, 9, 30, 11, "gate $g_t$\ninference: argmax = fine\ntraining: GT phase", fc="white",
        ec=C["phase"], fs=5.3)
    arrow(ax, (rx + 27, 14.5), (rx + 31, 14.5), color=C["phase"])
    ax.text(rx + 30.5, 3.6, "GT phase: fine $\\Leftrightarrow \\|x^{ee}_t - x^{place}\\|_{xy} < \\tau$ = 3 cm",
            ha="center", va="center", fontsize=5.1, color="#444")

    # ---------------- attention mask inset ----------------
    names = ["VLM", "Mag.", "Phase", "Prop.", "Act."]
    keys = ["vlm", "magnify", "phase", "proprio", "action"]
    allow = np.array([
        [1, 0, 0, 0, 0],
        [1, 1, 0, 0, 0],
        [1, 0, 1, 1, 0],
        [1, 0, 0, 1, 0],
        [1, 2, 1, 1, 1],  # 2 = gated
    ])
    s, gx, gy = 5.4, 192, 58
    ax.text(gx + 2.5 * s - 3, gy + 5 * s + 8.0, "Attention mask (query \u2192 key)", ha="center", va="bottom",
            fontsize=6.2, fontweight="bold")
    for i in range(5):
        for j in range(5):
            x, y = gx + j * s, gy + (4 - i) * s
            v = allow[i, j]
            fc = tint(C[keys[i]], 0.55) if v == 1 else ("white" if v == 0 else tint(C["magnify"], 0.25))
            ax.add_patch(Rectangle((x, y), s, s, fc=fc, ec="#BBBBBB", lw=0.4, zorder=3,
                                   hatch="////" if v == 2 else None))
            if v == 2:
                ax.text(x + s / 2, y + s / 2, "$g_t$", ha="center", va="center", fontsize=6.0, zorder=5,
                        fontweight="bold")
        ax.text(gx - 1.0, gy + (4 - i) * s + s / 2, names[i], ha="right", va="center", fontsize=5.2,
                color=C[keys[i]])
        ax.text(gx + i * s + s / 2, gy + 5 * s + 0.8, names[i], ha="left", va="bottom", fontsize=5.2,
                color=C[keys[i]], rotation=45, rotation_mode="anchor")
    ax.add_patch(Rectangle((gx, gy), 5 * s, 5 * s, fc="none", ec="#666", lw=0.6, zorder=4))
    ax.text(gx + 1.5 * s - 1.8, gy - 1.0, "phase never attends\nto the crop, so $g_t$\ncan gate action \u2192 mag.",
            ha="right", va="top", fontsize=4.9, color="#555")
    # gate -> gated mask cell
    poly(ax, [(rx + 61, 14.5), (234.5, 14.5), (234.5, 47.5), (gx + 1.5 * s, 47.5), (gx + 1.5 * s, gy)],
         color=C["phase"], ls=(0, (2.5, 1.5)))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "svg"):
        fig.savefig(out / f"closer_vla_architecture.{ext}")
    fig.savefig(out / "closer_vla_architecture.png", dpi=300)
    print("saved", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="docs/figures")
    ap.add_argument("--frame", default="/home/kist/vla_data/eval_frames/libero_object/t04_e00.png")
    ap.add_argument("--targets", default="config/target_bbox/eval_molmo.json")
    ap.add_argument("--key", default="libero_object/4/0")
    args = ap.parse_args()
    point = json.load(open(args.targets))["episodes"][args.key]["points"][0]
    img, crop, win = load_example(args.frame, point)
    draw(img, crop, win, point, args.out_dir)


if __name__ == "__main__":
    main()
