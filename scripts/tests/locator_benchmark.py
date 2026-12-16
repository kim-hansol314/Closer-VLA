"""
Benchmark of place-target locators (the module that picks the magnify crop center) against the hand-confirmed
boxes of scripts/data/box_editor (manual_points.json, status "confirmed").

Every model gets the same target phrase as the current pipeline (src/agent/target_parser.py, stored in
manual_points.json) and the same first frame (224 x 224, as in the training data), and returns one normalized
point (box center for box models) or None.

    # 1. predictions, one model per process (molmopoint conda env: transformers 4.57)
    python scripts/tests/locator_benchmark.py run --model owlv2 --out_dir $OUT
    # 2. table
    python scripts/tests/locator_benchmark.py report --out_dir $OUT

Metrics, per target:
    box hit   prediction inside the confirmed box (side 0.2 = the box the labels use)
    crop hit  the confirmed point inside the magnify window around the prediction (side 0.3), i.e. the target
              is in the crop the VLA sees
    error     normalized distance to the confirmed point (x 224 for pixels)
The confirmed points start from MolmoPoint's (the editor shows its box), so MolmoPoint is favored where the box
was accepted as is; the report also splits targets by whether the point was moved by hand.
    none      no prediction (magnify off for the episode)
"""

import argparse
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

ANNOT = "/home/kist/vla_data/annot"
SUITES = ["libero_90", "libero_10", "libero_goal", "libero_object", "libero_spatial"]
CROP = 0.3  # magnify window side (box 0.2 x 1.5)
QWEN_SCALE = 2  # 224 frames are only 8 x 8 Qwen patches; upscaled x2 (448) for the Qwen models


def category(phrase: str) -> str:
    if phrase.startswith("the empty area"):
        return "relative area"
    if re.match(r"^(put|place|stack|pick|push|open|close|turn)\b", phrase):
        return "unparsed clause"
    if re.search(r"drawer|compartment|microwave|stove|cabinet|shelf|rack|top of|cook", phrase):
        return "fixture / part"
    return "object"


def moved_by_hand(orig_point, gt_point, tol: float = 0.005) -> bool:
    return orig_point is None or np.hypot(orig_point[0] - gt_point[0], orig_point[1] - gt_point[1]) > tol


def load_samples(per_instruction: int = 5, seed: int = 0, gt: str = "confirmed"):
    """gt=confirmed: up to `per_instruction` confirmed episodes per instruction; gt=moved: every confirmed target
    whose point was moved by hand away from MolmoPoint's (no MolmoPoint bias in the ground truth); gt=accepted:
    every confirmed target left at MolmoPoint's point (moved + accepted = all confirmed targets)"""
    rng = random.Random(seed)
    samples = []
    for suite in SUITES:
        manual = json.load(open(f"{ANNOT}/{suite}/manual_points.json"))
        if gt in ("moved", "accepted"):
            orig = json.load(open(f"{ANNOT}/{suite}/points.json"))
            for key, v in sorted(manual.items()):
                if v["status"] != "confirmed":
                    continue
                for i, (t, p) in enumerate(zip(v["targets"], v["points"])):
                    if p is not None and moved_by_hand(orig[key]["points"][i], p) == (gt == "moved"):
                        samples.append({
                            "suite": suite, "key": key, "instruction": v["instruction"], "target_i": i,
                            "phrase": t, "gt": p, "size": v["sizes"][i],
                            "frame": f"{ANNOT}/{suite}/frames/{key}.png",
                        })
            continue
        by_instr = defaultdict(list)
        for key, v in sorted(manual.items()):
            if v["status"] == "confirmed":
                by_instr[v["instruction"]].append(key)
        for instr, keys in sorted(by_instr.items()):
            for key in rng.sample(keys, min(per_instruction, len(keys))):
                v = manual[key]
                for i, (t, p) in enumerate(zip(v["targets"], v["points"])):
                    if p is None:
                        continue
                    samples.append({
                        "suite": suite, "key": key, "instruction": instr, "target_i": i, "phrase": t,
                        "gt": p, "size": v["sizes"][i], "frame": f"{ANNOT}/{suite}/frames/{key}.png",
                    })
    return samples


# ---------------- models: (PIL image, phrase) -> normalized (x, y) or None ----------------#


def first_numbers(text, n=4):
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    return [float(x) for x in nums[:n]] if len(nums) >= n else None


class MolmoPoint:
    """current pipeline: src/agent/molmo_locator.py, retries on x2 / x3 frames when it answers none"""

    def __init__(self, device):
        from src.agent.molmo_locator import MolmoPointLocator

        self.loc = MolmoPointLocator(device=device)

    def __call__(self, image, phrase):
        from PIL import Image

        for scale in (1, 2, 3):
            im = image if scale == 1 else image.resize((image.width * scale, image.height * scale), Image.BICUBIC)
            _, pts = self.loc.point(im, f"Point to {phrase}.")
            if pts:
                return [pts[0][2] / im.width, pts[0][3] / im.height]
        return None


class GroundingDino:
    def __init__(self, device, ckpt="IDEA-Research/grounding-dino-base"):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.torch, self.device = torch, device
        self.processor = AutoProcessor.from_pretrained(ckpt)
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(ckpt).to(device).eval()

    def __call__(self, image, phrase):
        with self.torch.inference_mode():
            inputs = self.processor(images=image, text=phrase.lower().rstrip(".") + ".", return_tensors="pt").to(self.device)
            out = self.model(**inputs)
        score = out.logits.sigmoid()[0].max(-1).values  # [queries]
        cx, cy = out.pred_boxes[0, score.argmax(), :2].tolist()  # normalized cxcywh
        return [cx, cy]


class Owlv2:
    def __init__(self, device, ckpt="google/owlv2-base-patch16-ensemble"):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor

        self.torch, self.device = torch, device
        self.processor = Owlv2Processor.from_pretrained(ckpt)
        self.model = Owlv2ForObjectDetection.from_pretrained(ckpt).to(device).eval()

    def __call__(self, image, phrase):
        with self.torch.inference_mode():
            inputs = self.processor(text=[[phrase]], images=image, return_tensors="pt").to(self.device)
            out = self.model(**inputs)
        best = out.logits[0, :, 0].argmax()
        cx, cy = out.pred_boxes[0, best, :2].tolist()  # normalized on the padded square (224 frames are square)
        return [cx, cy]


class Florence2:
    TASK = "<CAPTION_TO_PHRASE_GROUNDING>"

    def __init__(self, device, ckpt="florence-community/Florence-2-large"):
        import torch
        from transformers import AutoProcessor, Florence2ForConditionalGeneration

        self.torch, self.device = torch, device
        self.processor = AutoProcessor.from_pretrained(ckpt)
        self.model = Florence2ForConditionalGeneration.from_pretrained(ckpt, dtype=torch.bfloat16).to(device).eval()

    def __call__(self, image, phrase):
        with self.torch.inference_mode():
            inputs = self.processor(text=self.TASK + phrase, images=image, return_tensors="pt").to(
                self.device, self.torch.bfloat16)
            ids = self.model.generate(**inputs, max_new_tokens=128, num_beams=3, do_sample=False)
        text = self.processor.batch_decode(ids, skip_special_tokens=False)[0]
        parsed = self.processor.post_process_generation(text, task=self.TASK, image_size=image.size)[self.TASK]
        if not parsed.get("bboxes"):
            return None
        x0, y0, x1, y1 = parsed["bboxes"][0]
        return [(x0 + x1) / 2 / image.width, (y0 + y1) / 2 / image.height]


class QwenVL:
    PROMPT = ('Locate {} in the image and output its bounding box in JSON format: '
              '[{{"bbox_2d": [x1, y1, x2, y2], "label": "..."}}].')

    def __init__(self, device, ckpt, relative_1000: bool):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.torch, self.relative_1000 = torch, relative_1000
        self.processor = AutoProcessor.from_pretrained(ckpt)
        self.model = AutoModelForImageTextToText.from_pretrained(ckpt, dtype=torch.bfloat16, device_map=device).eval()

    def __call__(self, image, phrase):
        from PIL import Image

        im = image.resize((image.width * QWEN_SCALE, image.height * QWEN_SCALE), Image.BICUBIC)
        messages = [{"role": "user", "content": [
            {"type": "image", "image": im}, {"type": "text", "text": self.PROMPT.format(phrase)}]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(self.model.device)
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=128, do_sample=False)
        text = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        m = re.search(r"bbox_2d\"?\s*:\s*\[([^\]]*)\]", text)
        box = first_numbers(m.group(1) if m else text)
        if box is None:
            return None, text
        x0, y0, x1, y1 = box
        if self.relative_1000:  # Qwen3-VL: 0-1000 of the image
            w = h = 1000.0
        else:  # Qwen2.5-VL: pixels of the (resized) input; 448 is a multiple of 28, kept as is
            grid = inputs["image_grid_thw"][0]
            h, w = float(grid[1] * 14), float(grid[2] * 14)
        return [(x0 + x1) / 2 / w, (y0 + y1) / 2 / h], text


MODELS = {
    "molmopoint": ("MolmoPoint-8B (current)", lambda d: MolmoPoint(d)),
    "grounding_dino": ("Grounding DINO-B", lambda d: GroundingDino(d)),
    "owlv2": ("OWLv2-B/16 ensemble", lambda d: Owlv2(d)),
    "florence2": ("Florence-2-large", lambda d: Florence2(d)),
    "qwen25vl": ("Qwen2.5-VL-7B", lambda d: QwenVL(d, "Qwen/Qwen2.5-VL-7B-Instruct", relative_1000=False)),
    "qwen3vl": ("Qwen3-VL-8B", lambda d: QwenVL(d, "Qwen/Qwen3-VL-8B-Instruct", relative_1000=True)),
}


def run(args):
    import torch
    from PIL import Image

    samples = load_samples(args.per_instruction, gt=args.gt)
    if args.limit:
        samples = samples[: args.limit]
    torch.cuda.reset_peak_memory_stats()
    model = MODELS[args.model][1](args.device)
    out_path = Path(args.out_dir) / f"{args.model}.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    warm = Image.open(samples[0]["frame"]).convert("RGB")
    model(warm, samples[0]["phrase"])  # warm-up, not timed
    with open(out_path, "w") as f:
        for i, s in enumerate(samples):
            image = Image.open(s["frame"]).convert("RGB")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            pred = model(image, s["phrase"])
            torch.cuda.synchronize()
            raw = None
            if isinstance(pred, tuple):
                pred, raw = pred
            f.write(json.dumps({**s, "pred": pred, "raw": raw, "sec": time.perf_counter() - t0}) + "\n")
            if i % 50 == 0:
                print(f"{args.model} {i}/{len(samples)}", flush=True)
    peak = torch.cuda.max_memory_allocated() / 1024**3
    json.dump({"model": args.model, "peak_vram_gb": peak, "n": len(samples)},
              open(Path(args.out_dir) / f"{args.model}.meta.json", "w"))
    print(f"done {args.model}: {len(samples)} targets, peak {peak:.1f} GB -> {out_path}")


def score(rows):
    """box / crop: the original criteria. Stricter ones use the real magnify window, which crop_to_bboxes pushes
    inside the image (center clamped to [0.15, 0.85]):
      crop_edge  GT inside that window
      strict     GT at least 0.05 (11 px) inside the window edge, so the object around the point is visible too
      inner      GT in the inner half of the window (at least 0.075 inside the edge)
      (no margin is asked on a window side lying on the image border: there is nothing beyond it to crop)
      d10 / d5   distance <= 10 / 5 px (224 px frame)
    a missing prediction counts as a miss everywhere"""
    hit = defaultdict(list)
    err, none = [], 0
    for r in rows:
        if r["pred"] is None:
            none += 1
            for k in ("box", "crop", "crop_edge", "strict", "inner", "d10", "d5"):
                hit[k].append(0)
            err.append(224 * np.sqrt(2))  # worst case, for the percentile
            continue
        (px, py), (gx, gy) = r["pred"], r["gt"]
        dx, dy = abs(px - gx), abs(py - gy)

        def inside(p, g, margin):
            lo = float(np.clip(p, CROP / 2, 1 - CROP / 2)) - CROP / 2
            hi = lo + CROP
            return lo + (margin if lo > 1e-6 else 0) <= g <= hi - (margin if hi < 1 - 1e-6 else 0)

        d = 224 * np.hypot(dx, dy)
        hit["box"].append(dx <= r["size"] / 2 and dy <= r["size"] / 2)
        hit["crop"].append(dx <= CROP / 2 and dy <= CROP / 2)
        for k, margin in (("crop_edge", 0), ("strict", 0.05), ("inner", CROP / 4)):
            hit[k].append(inside(px, gx, margin) and inside(py, gy, margin))
        hit["d10"].append(d <= 10)
        hit["d5"].append(d <= 5)
        err.append(d)
    n = len(rows)
    out = {k: 100 * np.mean(v) for k, v in hit.items()}
    found = [e for e, r in zip(err, rows) if r["pred"] is not None]
    return {"n": n, **out, "err_px": float(np.median(found)) if found else float("nan"),
            "p90_px": float(np.percentile(err, 90)), "none": 100 * none / n}


def gt_source(rows):
    """'accepted' if the confirmed point is MolmoPoint's original (points.json), 'moved' if it was corrected by hand"""
    orig = {su: json.load(open(f"{ANNOT}/{su}/points.json")) for su in SUITES}
    for r in rows:
        o = orig[r["suite"]][r["key"]]["points"][r["target_i"]]
        if not moved_by_hand(o, r["gt"]):
            r["gt_source"] = "accepted MolmoPoint"
        elif o is None:
            r["gt_source"] = "moved: MolmoPoint had none"
        elif max(abs(o[0] - r["gt"][0]), abs(o[1] - r["gt"][1])) <= CROP / 2:
            r["gt_source"] = "moved: small fix (MolmoPoint crop had it)"
        else:
            r["gt_source"] = "moved: large fix (MolmoPoint crop missed)"


def report(args):
    out = Path(args.out_dir)
    lines = ["| model | box hit % | crop hit % | median err (px) | none % | s / target | peak VRAM (GB) |",
             "|---|---|---|---|---|---|---|"]
    strict = ["| model | crop (edge-aware) % | strict crop % | inner half % | <=10px % | <=5px % | p90 err (px) |",
              "|---|---|---|---|---|---|---|"]
    per_cat, per_suite, per_src = defaultdict(dict), defaultdict(dict), defaultdict(dict)
    for name, (label, _) in MODELS.items():
        path = out / f"{name}.jsonl"
        if not path.exists():
            continue
        rows = [json.loads(l) for l in open(path)]
        gt_source(rows)
        meta = json.load(open(out / f"{name}.meta.json"))
        s = score(rows)
        sec = np.mean([r["sec"] for r in rows])
        lines.append(f"| {label} | {s['box']:.1f} | {s['crop']:.1f} | {s['err_px']:.1f} | {s['none']:.1f} | "
                     f"{sec:.2f} | {meta['peak_vram_gb']:.1f} |")
        strict.append(f"| {label} | {s['crop_edge']:.1f} | {s['strict']:.1f} | {s['inner']:.1f} | {s['d10']:.1f} | "
                      f"{s['d5']:.1f} | {s['p90_px']:.1f} |")
        for c in sorted({category(r["phrase"]) for r in rows}):
            sub = [r for r in rows if category(r["phrase"]) == c]
            per_cat[c][label] = (score(sub), len(sub))
        for g in sorted({r["gt_source"] for r in rows}):
            sub = [r for r in rows if r["gt_source"] == g]
            per_src[g][label] = (score(sub), len(sub))
        for su in SUITES:
            sub = [r for r in rows if r["suite"] == su]
            if sub:
                per_suite[su][label] = (score(sub), len(sub))
    lines += ["", "**stricter criteria** (see score())", "", *strict]
    labels = [MODELS[n][0] for n in MODELS if (out / f"{n}.jsonl").exists()]
    for title, key, table in (("crop hit % by target type", "crop", per_cat),
                              ("strict crop % by target type", "strict", per_cat),
                              ("crop hit % by suite", "crop", per_suite),
                              ("strict crop % by suite", "strict", per_suite),
                              ("crop hit % by ground-truth source", "crop", per_src),
                              ("strict crop % by ground-truth source", "strict", per_src)):
        lines += ["", f"**{title}**", "", "| | n | " + " | ".join(labels) + " |", "|---" * (len(labels) + 2) + "|"]
        for k, v in table.items():
            n = next(iter(v.values()))[1]
            lines.append(f"| {k} | {n} | " + " | ".join(f"{v[l][0][key]:.1f}" if l in v else "-" for l in labels) + " |")
    text = "\n".join(lines)
    print(text)
    (out / "report.md").write_text(text + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", choices=list(MODELS), required=True)
    r.add_argument("--out_dir", required=True)
    r.add_argument("--device", default="cuda")
    r.add_argument("--per_instruction", type=int, default=5)
    r.add_argument("--limit", type=int, default=0)
    r.add_argument("--gt", choices=["confirmed", "moved", "accepted"], default="confirmed")
    rp = sub.add_parser("report")
    rp.add_argument("--out_dir", required=True)
    a = p.parse_args()
    run(a) if a.cmd == "run" else report(a)
