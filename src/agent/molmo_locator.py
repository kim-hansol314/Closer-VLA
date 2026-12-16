"""
Place-target point from the instruction with MolmoPoint (allenai/MolmoPoint-8B), and the fixed-size magnify box.

    instruction -> place destination phrase(s) (src/agent/target_parser.py, left/right in the robot's frame)
                -> "Point to <phrase>." -> first point -> square box of side `box_size` around it

Needs transformers >= 4.57 with trust_remote_code (the `molmopoint` conda env), so it runs offline / in a
separate process from the VLA (scripts/data/annotate_molmo_targets.py).
"""

from typing import List, Optional

import numpy as np
import torch

from src.agent.target_parser import parse_targets

BOX_SIZE = 0.2  # normalized; the magnify window is 1.5x this (bbox_margin 0.25) -> 0.3 of the image


def point_to_box(x: float, y: float, box_size: float = BOX_SIZE) -> List[float]:
    """normalized point -> normalized (x0, y0, x1, y1); crop_to_bboxes keeps the window inside the image"""
    h = box_size / 2
    return [x - h, y - h, x + h, y + h]


class MolmoPointLocator:
    def __init__(self, ckpt: str = "allenai/MolmoPoint-8B", device: str = "cuda", robot_frame: bool = True):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        # HF weights are fp32 (34.7GB); bf16 (~17GB) fits on one GPU
        self.model = AutoModelForImageTextToText.from_pretrained(
            ckpt, trust_remote_code=True, dtype=torch.bfloat16, device_map=device
        )
        self.processor = AutoProcessor.from_pretrained(ckpt, trust_remote_code=True, padding_side="left")
        self.robot_frame = robot_frame

    @torch.inference_mode()
    def point(self, image, prompt: str, max_new_tokens: int = 200):
        """PIL image -> (raw text, [[object_id, image_num, x, y], ...]) in pixels of the input image"""
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}, {"type": "image", "image": image}]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_tensors="pt",
            return_dict=True, padding=True, return_pointing_metadata=True)
        metadata = inputs.pop("metadata")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = self.model.generate(
                **inputs, logits_processor=self.model.build_logit_processor_from_inputs(inputs),
                max_new_tokens=max_new_tokens)
        text = self.processor.post_process_image_text_to_text(
            out[:, inputs["input_ids"].size(1):], skip_special_tokens=False, clean_up_tokenization_spaces=False)[0]
        pts = self.model.extract_image_points(
            text, metadata["token_pooling"], metadata["subpatch_mapping"], metadata["image_sizes"])
        return text, [[float(v) for v in p] for p in pts]

    def locate(self, image, instruction: str, retry_scales=(2, 3)) -> dict:
        """-> {"targets": [phrase, ...], "points": [[x, y] or None, ...] normalized, "raw": [...]}

        On small frames (224 jpeg) MolmoPoint sometimes answers "There are none." for large fixtures (stove,
        microwave); those targets are asked again on the frame upscaled by `retry_scales`."""
        from PIL import Image

        targets = parse_targets(instruction, robot_frame=self.robot_frame)
        points, raw = [], []
        for t in targets:
            # a shorter phrase ("the wine rack" -> "the rack") was tried and pointed at the wrong object; a missing
            # box (magnify off) is safer than a wrong one
            for scale in (1, *retry_scales):
                im = image if scale == 1 else image.resize((image.width * scale, image.height * scale), Image.BICUBIC)
                text, pts = self.point(im, f"Point to {t}.")
                if pts:
                    break
            raw.append(text)
            points.append([pts[0][2] / im.width, pts[0][3] / im.height] if pts else None)
        return {"targets": targets, "points": points, "raw": raw}


class QwenVLLocator:
    """Same interface as MolmoPointLocator with Qwen3-VL grounding (bbox_2d, 0-1000 relative); the box center is the
    point. The 224 frame is upscaled x2 first (x3, x1 if it answers none) (scripts/tests/locator_benchmark.py: crop hit 90.0% vs MolmoPoint 81.5%
    on the 3048 hand-confirmed LIBERO targets, 79.7% vs 63.1% on fixtures)."""

    PROMPT = ('Locate {} in the image and output its bounding box in JSON format: '
              '[{{"bbox_2d": [x1, y1, x2, y2], "label": "..."}}].')

    def __init__(self, ckpt: str = "Qwen/Qwen3-VL-8B-Instruct", device: str = "cuda", robot_frame: bool = True,
                 scales=(2, 3, 1)):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(ckpt)
        self.model = AutoModelForImageTextToText.from_pretrained(ckpt, dtype=torch.bfloat16, device_map=device).eval()
        self.robot_frame, self.scales = robot_frame, scales

    @torch.inference_mode()
    def point(self, image, phrase: str, scale: int = 2, max_new_tokens: int = 128):
        """PIL image -> (raw text, normalized [x, y] or None)"""
        import re

        from PIL import Image

        im = image.resize((image.width * scale, image.height * scale), Image.BICUBIC)
        messages = [{"role": "user", "content": [
            {"type": "image", "image": im}, {"type": "text", "text": self.PROMPT.format(phrase)}]}]
        inputs = self.processor.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
        ).to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        text = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        m = re.search(r"bbox_2d\"?\s*:\s*\[([^\]]*)\]", text)
        nums = re.findall(r"-?\d+(?:\.\d+)?", m.group(1) if m else text)
        if len(nums) < 4:
            return text, None
        x0, y0, x1, y1 = (float(v) for v in nums[:4])
        return text, [float(np.clip((x0 + x1) / 2000, 0, 1)), float(np.clip((y0 + y1) / 2000, 0, 1))]

    def locate(self, image, instruction: str) -> dict:
        targets = parse_targets(instruction, robot_frame=self.robot_frame)
        points, raw = [], []
        for t in targets:
            # "There are none." happens on a few frames (goal: "the top of the cabinet"); ask again at other sizes
            for scale in self.scales:
                text, p = self.point(image, t, scale=scale)
                if p is not None:
                    break
            raw.append(text)
            points.append(p)
        return {"targets": targets, "points": points, "raw": raw}


def boxes_from_points(points: List[Optional[List[float]]], box_size: float = BOX_SIZE):
    """None if any target has no point (the episode is left unannotated -> magnify invalid)"""
    if not points or any(p is None for p in points):
        return None
    return [point_to_box(*p, box_size=box_size) for p in points]
