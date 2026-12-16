"""
MolmoPoint place-target boxes for LIBERO evaluation, computed ahead of time so MolmoPoint (~18 GB) never shares
the GPU with the VLA.

The first policy frame of every evaluation episode is reproduced exactly as scripts/eval_libero.py sees it
(same env seed, official initial state, `num_steps_wait` dummy steps, 180-degree rotation, resize_with_pad 224),
then pointed with the same procedure as the training annotation (scripts/data/annotate_molmo_targets.py).

    # 1. render (qdepth env, MUJOCO_GL=egl)
    python scripts/data/precompute_eval_targets.py render --suites libero_goal libero_10 --out_dir $OUT
    # 2. point (molmopoint env)
    python scripts/data/precompute_eval_targets.py point --out_dir $OUT --out_path config/target_bbox/eval_molmo.json
    #    Qwen3-VL instead (better on fixtures, docs/locator_benchmark.md):
    python scripts/data/precompute_eval_targets.py point --locator qwen3vl --out_dir $OUT --out_path config/target_bbox/eval_qwen3vl.json
    # 3. evaluate with --args.target-points-path config/target_bbox/eval_molmo.json
    # optional: correct by hand (scripts/data/box_editor.py --eval), then
    python scripts/data/precompute_eval_targets.py merge --out_dir $OUT --out_path config/target_bbox/eval_manual.json
"""

import argparse
import json
import os
import pathlib
import sys

sys.path.append(os.path.expanduser("./"))

SUITES = ["libero_goal", "libero_object", "libero_spatial", "libero_10"]


def render(args):
    import numpy as np
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from PIL import Image

    from scripts.utils.preprocess import convert_to_uint8, resize_with_pad

    out = pathlib.Path(args.out_dir)
    index = []
    for suite in args.suites:
        (out / suite).mkdir(parents=True, exist_ok=True)
        bm = benchmark.get_benchmark_dict()[suite]()
        for task_id in range(bm.n_tasks):
            task = bm.get_task(task_id)
            init_states = bm.get_task_init_states(task_id)
            bddl = pathlib.Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
            # same as eval_libero._get_libero_env
            env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
            env.seed(args.seed)
            for ep in range(min(args.num_trials_per_task, len(init_states))):
                env.reset()
                obs = env.set_init_state(init_states[ep])
                for _ in range(args.num_steps_wait):
                    obs, *_ = env.step([0.0] * 6 + [-1.0])
                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                img = convert_to_uint8(resize_with_pad(img, args.resize_size, args.resize_size))
                f = out / suite / f"t{task_id:02d}_e{ep:02d}.png"
                Image.fromarray(img).save(f)
                index.append({"suite": suite, "task_id": task_id, "episode": ep, "instruction": task.language,
                              "file": str(f)})
            env.close()
        print(suite, "rendered", flush=True)
    meta = {"seed": args.seed, "num_steps_wait": args.num_steps_wait, "resize_size": args.resize_size}
    json.dump({"meta": meta, "frames": index}, open(out / "index.json", "w"))


def merge(args):
    """eval boxes with the corrections from scripts/data/box_editor.py --eval (<out_dir>/manual_points.json)"""
    from src.agent.molmo_locator import point_to_box

    result = json.load(open(args.molmo_path))
    manual = json.load(open(pathlib.Path(args.out_dir) / "manual_points.json"))
    for k, m in manual.items():
        ep = result["episodes"][k]
        ep.update(points=m["points"], source=f"manual_{m['status']}",
                  bboxes=None if any(p is None for p in m["points"])
                  else [point_to_box(*p, box_size=s) for p, s in zip(m["points"], m["sizes"])])
    result["meta"]["manual"] = len(manual)
    json.dump(result, open(args.out_path, "w"))
    print(f"{len(manual)} manual episodes merged -> {args.out_path}")


def point(args):
    from PIL import Image

    from src.agent.molmo_locator import MolmoPointLocator, QwenVLLocator, boxes_from_points

    out = pathlib.Path(args.out_dir)
    idx = json.load(open(out / "index.json"))
    if args.locator == "qwen3vl":
        ckpt = args.ckpt or "Qwen/Qwen3-VL-8B-Instruct"
        loc = QwenVLLocator(ckpt, robot_frame=not args.image_frame)
    else:
        ckpt = args.ckpt or "allenai/MolmoPoint-8B"
        loc = MolmoPointLocator(ckpt, robot_frame=not args.image_frame)
    result = {"meta": {**idx["meta"], "box_size": args.box_size, "source": ckpt.split("/")[-1]}, "episodes": {}}
    for i, r in enumerate(idx["frames"]):
        found = loc.locate(Image.open(r["file"]).convert("RGB"), r["instruction"])
        boxes = boxes_from_points(found["points"], args.box_size)
        result["episodes"][f"{r['suite']}/{r['task_id']}/{r['episode']}"] = {
            "instruction": r["instruction"], **found, "bboxes": boxes}
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(idx['frames'])}", flush=True)
    pathlib.Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(result, open(args.out_path, "w"))
    n_none = sum(v["bboxes"] is None for v in result["episodes"].values())
    print(f"{len(result['episodes'])} episodes ({n_none} without a box) -> {args.out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["render", "point", "merge"])
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--suites", nargs="+", default=SUITES)
    ap.add_argument("--num_trials_per_task", type=int, default=50)
    ap.add_argument("--num_steps_wait", type=int, default=10)  # eval_libero default
    ap.add_argument("--seed", type=int, default=7)  # eval_libero default
    ap.add_argument("--resize_size", type=int, default=224)
    ap.add_argument("--locator", choices=["molmopoint", "qwen3vl"], default="molmopoint")
    ap.add_argument("--ckpt", default=None, help="default: allenai/MolmoPoint-8B or Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--image_frame", action="store_true")
    ap.add_argument("--box_size", type=float, default=0.2)
    ap.add_argument("--out_path", default="config/target_bbox/eval_molmo.json")
    ap.add_argument("--molmo_path", default="config/target_bbox/eval_molmo.json", help="merge: MolmoPoint boxes")
    args = ap.parse_args()
    {"render": render, "point": point, "merge": merge}[args.mode](args)
