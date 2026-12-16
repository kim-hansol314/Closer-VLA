import argparse
import collections
import json
import dataclasses
import logging
import math
import pathlib
from typing import Optional

import cv2
import imageio
from libero.libero import benchmark
from libero.libero import get_libero_path
from libero.libero.envs import OffScreenRenderEnv
import numpy as np
import torch
import tqdm
import tyro
import hydra

import sys
import os

# repo root first: an editable install of another repo's `src` package (e.g. QDepth-VLA in the qdepth env)
# would otherwise shadow this one
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.model.vla.pizero import PiZeroInference
from scripts.utils.preprocess import convert_to_uint8, resize_with_pad
from scripts.utils.load_model import load_checkpoint
from src.model.vla.upscale import METHODS as UPSCALE_METHODS
from src.utils.ablation_flags import ON_OFF, apply_to_cfg, describe
from omegaconf import OmegaConf, DictConfig

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256  # resolution used to render training data


@dataclasses.dataclass
class Args:
    #################################################################################################################
    # Model parameters
    #################################################################################################################

    resize_size: int = 224
    replan_steps: int = 4
    cfg_path: str = "./config/eval/libero.yaml"
    cfg: DictConfig = dataclasses.field(init=False)

    #################################################################################################################
    # Magnify target detection --- keep identical to scripts/data/annotate_target_bbox.py
    #################################################################################################################
    # MolmoPoint boxes from scripts/data/precompute_eval_targets.py; if set, used instead of the Grounding DINO detector
    target_points_path: Optional[str] = None
    target_phrases_path: Optional[str] = "config/target_bbox/libero_phrases.json"
    detector_model_id: str = "IDEA-Research/grounding-dino-base"
    detector_box_threshold: float = 0.3
    detector_text_threshold: float = 0.25

    #################################################################################################################
    # LIBERO environment-specific parameters
    #################################################################################################################
    task_suite_name: str = (
        "libero_goal"  # Task suite. Options: libero_spatial, libero_object, libero_goal, libero_10
    )
    num_steps_wait: int = 10  # Number of steps to wait for objects to stabilize i n sim
    num_trials_per_task: int = 50  # Number of rollouts per task

    #################################################################################################################
    # Utils
    #################################################################################################################
    video_out_path: str = ""  # default: eval_videos/<task_suite_name>
    checkpoint_path: str = ""  # overrides cfg.checkpoint_path
    dataset_statistics_path: str = ""  # default: config/<task_suite_name>_statistics.json (stage-3 training data)
    num_tasks: int = 0  # 0 = every task in the suite; a small number for a quick test

    seed: int = 7  # Random Seed (for reproducibility)

    #################################################################################################################
    # Component switches --- must match the training run (src/utils/ablation_flags.py)
    #################################################################################################################
    crop: Optional[str] = None  # on / off: magnify expert with the place-target crop
    phase: Optional[str] = None  # on / off: phase expert gating the crop
    upscaling: Optional[str] = None  # bilinear / bicubic / esrgan_x2plus / esrgan_x4plus / ...
    # once the predicted phase opens the crop it stays open until the next gripper release (training labels use
    # the same rule, data.train.phase_labels.latch)
    phase_latch: bool = True
    # a release followed by a close within this horizontal distance (m) is a re-grasp: the target switch and the
    # latch reset it caused are undone (same rule as REGRASP_DIST in scripts/data/annotate_molmo_targets.py)
    regrasp_dist: float = 0.12

    def __post_init__(self):
        # Load YAML config into cfg field
        self.cfg: DictConfig = OmegaConf.load(self.cfg_path)
        flags = argparse.Namespace(crop=self.crop, phase=self.phase, upscaling=self.upscaling)
        for name, value, allowed in (("crop", self.crop, ON_OFF), ("phase", self.phase, ON_OFF),
                                     ("upscaling", self.upscaling, UPSCALE_METHODS)):
            if value is not None and value not in allowed:
                raise ValueError(f"--args.{name} must be one of {allowed}, got {value}")
        self.cfg = apply_to_cfg(self.cfg, flags)
        if self.checkpoint_path:
            self.cfg.checkpoint_path = self.checkpoint_path
        self.cfg.env.adapter.dataset_statistics_path = (
            self.dataset_statistics_path or f"config/{self.task_suite_name}_statistics.json"
        )
        if not self.video_out_path:
            self.video_out_path = f"eval_videos/{self.task_suite_name}"
        logging.info(f"Components: {describe(self.cfg)}")


def eval_libero(args: Args) -> None:
    # Set random seed
    np.random.seed(args.seed)

    # Initialize LIBERO task suite
    benchmark_dict = benchmark.get_benchmark_dict()
    task_suite = benchmark_dict[args.task_suite_name]()
    num_tasks_in_suite = task_suite.n_tasks
    logging.info(f"Task suite: {args.task_suite_name}")

    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    if args.task_suite_name == "libero_spatial":
        max_steps = 220  # longest training demo has 193 steps
    elif args.task_suite_name == "libero_object":
        max_steps = 280  # longest training demo has 254 steps
    elif args.task_suite_name == "libero_goal":
        max_steps = 300  # longest training demo has 270 steps
    elif args.task_suite_name == "libero_10":
        max_steps = 520  # longest training demo has 505 steps
    elif args.task_suite_name == "libero_90":
        max_steps = 400  # longest training demo has 373 steps
    else:
        raise ValueError(f"Unknown task suite: {args.task_suite_name}")
    
    # load pi0 model
    device = "cuda" if torch.cuda.is_available() else "cpu"

    client = PiZeroInference(args.cfg, use_ddp=False)
    load_checkpoint(client, args.cfg.checkpoint_path)
    client = client.to(device)
    print(f'model loaded!  device: {device}')

    locator, eval_targets = None, None
    if client.use_magnify and args.target_points_path:
        eval_targets = json.load(open(args.target_points_path))
        meta = eval_targets["meta"]
        assert meta["seed"] == args.seed and meta["num_steps_wait"] == args.num_steps_wait, (
            f"precomputed targets were rendered with {meta}, eval uses seed {args.seed} / wait {args.num_steps_wait}"
        )
        logging.info(f"MolmoPoint targets from {args.target_points_path} ({len(eval_targets['episodes'])} episodes)")
    elif client.use_magnify:
        from src.agent.target_locator import TargetLocator

        locator = TargetLocator(
            model_id=args.detector_model_id,
            phrases_path=args.target_phrases_path,
            box_threshold=args.detector_box_threshold,
            text_threshold=args.detector_text_threshold,
            device=device,
        )

    # Start evaluation
    total_episodes, total_successes = 0, 0
    # tokenizer / processor built once (originally rebuilt at every replan)
    env_adapter = hydra.utils.instantiate(args.cfg.env.adapter)
    dtype = torch.bfloat16 if args.cfg.get("use_bf16", False) else torch.float32

    for task_id in tqdm.tqdm(range(args.num_tasks or num_tasks_in_suite)):
        # Get task
        task = task_suite.get_task(task_id)

        # Get default LIBERO initial states
        initial_states = task_suite.get_task_init_states(task_id)

        # Initialize LIBERO environment and task description
        env, task_description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, args.seed)

        # Start episodes
        task_episodes, task_successes = 0, 0
        for episode_idx in tqdm.tqdm(range(args.num_trials_per_task)):
            logging.info(f"\nTask: {task_description}")

            # Reset environment
            env.reset()
            action_plan = collections.deque()

            # Set initial states
            obs = env.set_init_state(initial_states[episode_idx])

            # Setup
            t = 0
            replay_images = []
            target = None  # detected once per episode, after objects settle
            if eval_targets is not None:
                # one box per place target; advances after each gripper release (close -> open)
                found = eval_targets["episodes"].get(f"{args.task_suite_name}/{task_id}/{episode_idx}", {})
                bboxes = found.get("bboxes") or []
                target = {"bboxes": bboxes, "k": 0, **({"bbox": bboxes[0]} if bboxes else {})}
                logging.info(f"Target: {found.get('targets')} {bboxes}")
            phase_pred, magnify_gate = None, None
            latched = False  # phase latch, reset at every gripper release
            releases = ReleaseTracker(target, args.regrasp_dist)
            use_latch = args.phase_latch and client.use_magnify and client.use_phase

            logging.info(f"Starting episode {task_episodes+1}...")
            while t < max_steps + args.num_steps_wait:
                try:
                    # IMPORTANT: Do nothing for the first few timesteps because the simulator drops objects
                    # and we need to wait for them to fall
                    if t < args.num_steps_wait:
                        obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                        t += 1
                        continue

                    # Get preprocessed image
                    # IMPORTANT: rotate 180 degrees to match train preprocessing
                    img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                    img = convert_to_uint8(
                        resize_with_pad(img, args.resize_size, args.resize_size)
                    )

                    if locator is not None and target is None:
                        target = locator.locate(img, str(task_description)) or {}
                        logging.info(f"Target: {target}")

                    if not action_plan:
                        # Finished executing previous action chunk -- compute new chunk
                        # Prepare observations dict

                        inputs = env_adapter.preprocess(img, obs, str(task_description))
                        causal_mask, position_ids = client.build_causal_mask_and_position_ids(
                            inputs["attention_mask"], dtype=dtype
                        )
                        image_text_proprio_mask, action_mask = (
                            client.split_full_mask_into_submasks(causal_mask)
                        )
                        model_inputs = {
                            "input_ids": inputs["input_ids"],
                            "pixel_values": inputs["pixel_values"].to(dtype),
                            "image_text_proprio_mask": image_text_proprio_mask,
                            "action_mask": action_mask,
                            "proprios": inputs["proprios"].to(dtype),
                            **{f"{name}_position_ids": ids for name, ids in position_ids.items()},
                        }
                        if client.use_magnify:
                            magnify_valid = torch.tensor(["bbox" in target])
                            magnify_inputs = client.prepare_magnify_inputs(
                                torch.as_tensor(img).permute(2, 0, 1)[None],
                                torch.tensor([target.get("bbox", [0.0, 0.0, 1.0, 1.0])]),
                                magnify_valid,
                            )
                            model_inputs["magnify_pixel_values"] = magnify_inputs["magnify_pixel_values"].to(dtype)
                            model_inputs["target_bboxes"] = magnify_inputs["target_bboxes"].to(dtype)
                            model_inputs["magnify_valid"] = magnify_valid
                            if use_latch:
                                model_inputs["phase_latched"] = torch.tensor([latched])
                        model_inputs = {k: v.to(device) for k, v in model_inputs.items()}
                        # using bf16 shows ~0.001 difference in action inferred when using vs. not using kv cache (infer_action_naive, needs to pass in full causal_mask instead), if starting from the same initial noise. no difference when using float32
                        # https://github.com/huggingface/transformers/issues/25420#issuecomment-1775317535
                        with torch.inference_mode():
                            actions, phase_logits, magnify_gate = client.infer_action(
                                **model_inputs, return_phase=True
                            )
                        if phase_logits is not None:
                            phase_pred = int(phase_logits[0].argmax())
                            if use_latch and phase_pred in client.magnify_gate_phases:
                                latched = True
                        action_chunk = env_adapter.postprocess(actions[0].float().cpu().numpy())
                        assert (
                            len(action_chunk) >= args.replan_steps
                        ), f"We want to replan every {args.replan_steps} steps, but policy only predicts {len(action_chunk)} steps."
                        action_plan.extend(action_chunk[: args.replan_steps])

                    # Save preprocessed image for replay video, with the target box (green if magnify is attended) and phase
                    replay_images.append(_annotate_frame(img, target, phase_pred, magnify_gate, latched))

                    action = action_plan.popleft()

                    # Execute action in environment
                    obs, reward, done, info = env.step(action.tolist())
                    # libero gripper action: +1 close, -1 open; a release moves on to the next place target
                    event = releases.step(action[-1], obs["robot0_eef_pos"], latched)
                    if event == "release":
                        latched = False
                    elif event == "regrasp":
                        latched = releases.latched_before
                        logging.info(f"t={t}: re-grasp, target {target.get('k') if target else None} kept")
                    if done:
                        task_successes += 1
                        total_successes += 1
                        break
                    t += 1

                except Exception as e:
                    logging.error(f"Caught exception: {e}")
                    break

            task_episodes += 1
            total_episodes += 1

            # Save a replay video of the episode
            suffix = "success" if done else "failure"
            task_segment = task_description.replace(" ", "_")
            imageio.mimwrite(
                pathlib.Path(args.video_out_path) / f"t{task_id:02d}_rollout{episode_idx}_{task_segment}_{suffix}.mp4",
                [np.asarray(x) for x in replay_images],
                fps=10,
            )

            # Log current results
            logging.info(f"Success: {done}")
            logging.info(f"# episodes completed so far: {total_episodes}")
            logging.info(f"# successes: {total_successes} ({total_successes / total_episodes * 100:.1f}%)")

        # Log final results
        logging.info(f"Current task success rate: {float(task_successes) / float(task_episodes)}")
        logging.info(f"Current total success rate: {float(total_successes) / float(total_episodes)}")

    logging.info(f"Total success rate: {float(total_successes) / float(total_episodes)}")
    logging.info(f"Total episodes: {total_episodes}")


class ReleaseTracker:
    """Gripper releases at eval, as in the training labels (scripts/data/annotate_molmo_targets.py): a release
    (close -> open) moves the target box on to the next place target; if the gripper closes again within
    `regrasp_dist` (horizontal) of where it opened, it was a re-grasp and the switch is undone."""

    def __init__(self, target, regrasp_dist):
        self.target, self.regrasp_dist = target, regrasp_dist
        self.prev, self.undo, self.latched_before = None, None, False
        self.latched = False  # caller's latch, recorded at a release so a re-grasp can restore it

    def step(self, gripper, eef_pos, latched=None):
        """gripper: libero action (+1 close, -1 open); returns "release", "regrasp" or None"""
        if latched is not None:
            self.latched = latched
        prev, self.prev = self.prev, gripper
        if prev is None:
            return None
        xy, boxes = np.asarray(eef_pos[:2], dtype=float), (self.target or {}).get("bboxes")
        if prev > 0 > gripper:
            self.undo = {"xy": xy, "k": self.target["k"] if boxes else None, "latched": self.latched}
            if boxes:
                self._set(min(self.target["k"] + 1, len(boxes) - 1))
            return "release"
        if prev < 0 < gripper and self.undo is not None:
            undo, self.undo = self.undo, None
            if np.linalg.norm(xy - undo["xy"]) < self.regrasp_dist:
                if undo["k"] is not None:
                    self._set(undo["k"])
                self.latched_before = undo["latched"]
                return "regrasp"
        return None

    def _set(self, k):
        self.target["k"] = k
        self.target["bbox"] = self.target["bboxes"][k]


def _annotate_frame(img, target, phase_pred, magnify_gate, latched=False):
    if not target and phase_pred is None:
        return img
    img = img.copy()
    if target and "bbox" in target:
        height, width = img.shape[:2]
        x0, y0, x1, y1 = target["bbox"]
        gate_on = magnify_gate is not None and bool(magnify_gate[0])
        cv2.rectangle(
            img,
            (int(x0 * width), int(y0 * height)),
            (int(x1 * width), int(y1 * height)),
            (0, 255, 0) if gate_on else (255, 0, 0),
            1,
        )
    if phase_pred is not None:
        cv2.putText(img, f"phase {phase_pred}" + (" (latched)" if latched else ""), (4, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    return img


def _get_libero_env(task, resolution, seed):
    """Initializes and returns the LIBERO environment, along with the task description."""
    task_description = task.language
    task_bddl_file = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env_args = {"bddl_file_name": task_bddl_file, "camera_heights": resolution, "camera_widths": resolution}
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)  # IMPORTANT: seed seems to affect object positions even when using fixed initial state
    return env, task_description


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_libero)
