"""
Per-episode, per-step magnify targets and distance phase labels with MolmoPoint (no depth).

    1. cameras  (qdepth env, MUJOCO_GL=egl)  agentview world->pixel matrix of every LIBERO task, by instruction
    2. dump     (qdepth env)                 per episode of the training data (resize_224): key, first frame,
                                             EE xyz trajectory (proprio[:, :3]) and gripper actions
    3. point    (molmopoint env)             MolmoPoint place-target point(s) on the first frame
    4. labels   (any env)                    boxes + per-step target index + horizontal distance to the target

Labels (step 4), per episode with K targets (e.g., "left plate", "right plate"):
  - the active target advances after each gripper release (close -> open), and stays at the last one
  - a release followed by a close within REGRASP_DIST (horizontal) of where it opened is a re-grasp, not a
    release (the object was dropped / adjusted, or the robot picks up the stack it just made)
  - each segment between releases has a 3D reference point, the EE position at the release that ends it
    (where the object was actually placed); the segment after the last release reuses the last release point
  - a demo that ends with the gripper still closed (book into the caddy, turning the stove knob) treats its last
    step as a release
  - an episode without any release (open the drawer, push the plate) uses the EE position where its projection
    comes closest to the MolmoPoint point, i.e. where the robot touches the handle / object
  - target_dist[t] = horizontal distance between the EE and the active reference point; phase = target_dist < tau
  - segment[t] = index of the release that ends t's segment, -1 after the last release (or without any); with
    phase_labels.latch the phase goes 0 -> 1 once per segment, at the start of the last approach to the release
    (config: data.train.phase_labels.mode=distance, tau)

    python scripts/data/annotate_molmo_targets.py cameras --out_dir $OUT
    python scripts/data/annotate_molmo_targets.py dump    --data_path $VLA_DATA_DIR/resize_224 --out_dir $OUT
    python scripts/data/annotate_molmo_targets.py point   --out_dir $OUT
    python scripts/data/annotate_molmo_targets.py labels  --out_dir $OUT --out_path config/target_bbox/<name>.json

Boxes corrected by hand with scripts/data/box_editor.py (<out_dir>/manual_points.json) replace the MolmoPoint ones
in the labels step; each episode records its "source" (molmo / manual_confirmed / manual_copied).
"""

import argparse
import json
import os
import pickle
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.append(os.path.expanduser("./"))

CAM = "agentview"
RENDER = 256  # LIBERO render size used for the camera matrix (normalized coords are resolution free)
REGRASP_DIST = 0.12  # m, horizontal: a release followed by a close within this distance is a re-grasp


# ---------- 1. cameras ----------#


def cameras(args):
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.camera_utils import get_camera_transform_matrix

    out = defaultdict(list)
    for suite in ["libero_90", "libero_goal", "libero_object", "libero_spatial", "libero_10"]:
        bm = benchmark.get_benchmark_dict()[suite]()
        for tid in range(bm.n_tasks):
            t = bm.get_task(tid)
            env = OffScreenRenderEnv(
                bddl_file_name=os.path.join(get_libero_path("bddl_files"), t.problem_folder, t.bddl_file),
                camera_heights=RENDER, camera_widths=RENDER)
            env.reset()
            M = get_camera_transform_matrix(env.sim, CAM, RENDER, RENDER)
            out[t.language.lower().strip()].append({"suite": suite, "task_id": tid, "M": M.tolist()})
            env.close()
        print(suite, "done", flush=True)
    path = Path(args.out_dir) / "camera_mats.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(path, "w"))
    amb = [k for k, v in out.items() if len(v) > 1 and not all(np.allclose(v[0]["M"], u["M"]) for u in v)]
    print(f"{len(out)} instructions -> {path}; {len(amb)} with different cameras across tasks")


def project(M, xyz):
    """world xyz [T, 3] -> normalized (x, y) in the stored (180-degree rotated) agentview image"""
    p = np.c_[xyz, np.ones(len(xyz))] @ np.asarray(M).T
    row, col = p[:, 1] / p[:, 2], p[:, 0] / p[:, 2]
    return np.stack([(RENDER - 1 - col) / RENDER, row / RENDER], 1)


# ---------- 2. dump ----------#


def dump(args):
    import tensorflow as tf
    import tensorflow_datasets as tfds
    from PIL import Image

    import src.data.dlimp as dl
    from src.data.oxe.oxe_dataset_configs import OXE_DATASET_CONFIGS
    from src.data.oxe.oxe_standardization_transforms import OXE_STANDARDIZATION_TRANSFORMS
    from src.data.utils.target_bbox import episode_key

    tf.config.set_visible_devices([], "GPU")
    builder = tfds.builder(args.dataset, data_dir=args.data_path)
    image_key = OXE_DATASET_CONFIGS[args.dataset]["image_obs_keys"]["primary"]
    standardize_fn = OXE_STANDARDIZATION_TRANSFORMS[args.dataset]

    def episode(traj):  # same key as make_dataset_from_rlds.restructure
        traj = standardize_fn(traj)
        first = traj["observation"][image_key][0]
        return {"key": episode_key(first), "image": first, "instruction": traj["language_instruction"][0],
                "xyz": traj["observation"]["proprio"][:, :3], "gripper": traj["action"][:, -1]}

    out = Path(args.out_dir)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    eps = []
    ds = dl.DLataset.from_rlds(builder, split="all", shuffle=False).traj_map(episode)
    for e in ds.as_numpy_iterator():
        key = str(e["key"])
        img = tf.io.decode_image(e["image"], expand_animations=False).numpy()
        Image.fromarray(img).save(out / "frames" / f"{key}.png")
        eps.append({"key": key, "instruction": e["instruction"].decode(), "xyz": e["xyz"].astype(np.float32),
                    "gripper": e["gripper"].astype(np.float32)})
        if len(eps) % 500 == 0:
            print(len(eps), "episodes", flush=True)
    dup = [k for k, n in Counter(e["key"] for e in eps).items() if n > 1]
    pickle.dump(eps, open(out / "episodes.pkl", "wb"))
    print(f"{len(eps)} episodes -> {out} ({len(dup)} duplicate keys)")


# ---------- 3. point ----------#


def point(args):
    from PIL import Image

    from src.agent.molmo_locator import MolmoPointLocator

    out = Path(args.out_dir)
    eps = pickle.load(open(out / "episodes.pkl", "rb"))
    path = out / "points.json"
    done = json.load(open(path)) if path.exists() else {}
    loc = MolmoPointLocator(args.ckpt, robot_frame=not args.image_frame)
    for i, e in enumerate(eps):
        prev = done.get(e["key"])
        if prev is not None and not (args.redo_missing and any(p is None for p in prev["points"])):
            continue
        done[e["key"]] = loc.locate(Image.open(out / "frames" / f"{e['key']}.png").convert("RGB"), e["instruction"])
        if (i + 1) % 200 == 0:
            json.dump(done, open(path, "w"))
            print(f"{i + 1}/{len(eps)}", flush=True)
    json.dump(done, open(path, "w"))
    print(f"{len(done)} episodes pointed -> {path}")


# ---------- 4. labels ----------#


def episode_labels(e, pts, cams, box_size):
    """-> dict for the json, or (None, reason); pts may carry per-target "sizes" (manual boxes)"""
    from src.agent.molmo_locator import boxes_from_points, point_to_box

    boxes = boxes_from_points(pts["points"], box_size)
    if boxes is None:
        return None, "no point"
    if pts.get("sizes"):
        boxes = [point_to_box(*p, box_size=s) for p, s in zip(pts["points"], pts["sizes"])]
    xyz, closed = e["xyz"], e["gripper"] > 0.5  # standardized libero gripper: 1 close, 0 open
    T, K = len(xyz), len(boxes)
    releases, regrasps = [], 0
    for t in np.nonzero(closed[:-1] & ~closed[1:])[0] + 1:
        again = np.nonzero(closed[t:])[0]
        # re-grasp: the gripper closes again near where it opened (dropped / adjusted the object, or picks up
        # the stack it just made), so nothing was placed at a new target. Measured on the demos, the next close
        # is < 0.1 m away after a re-grasp and > 0.15 m after a placement (moving on to the next object).
        if len(again) and np.linalg.norm(xyz[t + again[0], :2] - xyz[t, :2]) < REGRASP_DIST:
            regrasps += 1
            continue
        releases.append(int(t))
    if closed[-1]:  # demo ends still holding (book into the caddy, turning the stove knob): the last step places
        releases.append(T - 1)
    seg = np.searchsorted(np.array(releases), np.arange(T), side="left")  # releases strictly before t
    target_index = np.minimum(seg, K - 1)
    if releases:
        refs = [xyz[r] for r in releases] + [xyz[releases[-1]]]
        ref_type = "release"
    else:
        M = (cams.get(e["instruction"].lower().strip()) or [{}])[0].get("M")
        if M is None:
            return None, "no camera"
        uv = project(M, xyz)
        t_star = int(np.argmin(np.linalg.norm(uv - np.array(pts["points"][0]), axis=1)))
        refs = [xyz[t_star]]
        ref_type = "closest"
    ref = np.stack([refs[min(s, len(refs) - 1)] for s in seg])
    dist = np.linalg.norm(xyz[:, :2] - ref[:, :2], axis=1)
    return {"instruction": e["instruction"], "targets": pts["targets"], "points": pts["points"],
            "bboxes": boxes, "target_index": target_index.tolist(), "segment": np.where(seg < len(releases), seg, -1).tolist(),
            "target_dist": np.round(dist, 4).tolist(), "ref_type": ref_type, "num_releases": len(releases),
            "num_regrasps": regrasps}, None


def labels(args):
    out = Path(args.out_dir)
    eps = pickle.load(open(out / "episodes.pkl", "rb"))
    pts = json.load(open(out / "points.json"))
    cams = json.load(open(args.camera_mats)) if args.camera_mats else {}
    # corrections from scripts/data/box_editor.py replace the MolmoPoint points
    manual_path = out / "manual_points.json"
    manual = {} if args.no_manual or not manual_path.exists() else json.load(open(manual_path))
    episodes, skipped = {}, Counter()
    for e in eps:
        if e["key"] in manual:
            m = manual[e["key"]]
            src = {"targets": m["targets"], "points": m["points"], "sizes": m["sizes"], "source": f"manual_{m['status']}"}
        elif e["key"] in pts:
            src = {**pts[e["key"]], "source": "molmo"}
        else:
            skipped["not pointed"] += 1
            continue
        lab, reason = episode_labels(e, src, cams, args.box_size)
        if lab is not None:
            lab["source"] = src["source"]
        if lab is None:
            skipped[reason] += 1
            continue
        episodes[e["key"]] = lab
    Path(args.out_path).parent.mkdir(parents=True, exist_ok=True)
    json.dump({"dataset": args.dataset, "source": "MolmoPoint-8B", "box_size": args.box_size,
               "episodes": episodes}, open(args.out_path, "w"))

    # summary: fraction of steps labelled fine (phase 1)
    for tau in (0.03, 0.04, 0.05):
        frac = [np.mean(np.array(lab["target_dist"]) < tau) for lab in episodes.values()]
        print(f"tau {tau:.2f}: fine-phase steps {100 * np.mean(frac):.1f}%")
    print(f"manual: {dict(Counter(v['source'] for v in episodes.values()))}")
    print(f"labelled {len(episodes)} / {len(eps)} episodes, skipped {dict(skipped)}, "
          f"ref types {dict(Counter(v['ref_type'] for v in episodes.values()))} -> {args.out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["cameras", "dump", "point", "labels"])
    ap.add_argument("--out_dir", required=True, help="work dir for frames / episodes / points")
    ap.add_argument("--data_path", default=f"{os.environ.get('VLA_DATA_DIR', '')}/resize_224")
    ap.add_argument("--dataset", default="libero_dataset")
    ap.add_argument("--ckpt", default="allenai/MolmoPoint-8B")
    ap.add_argument("--image_frame", action="store_true", help="do not swap left/right to the robot's frame")
    ap.add_argument("--redo_missing", action="store_true", help="point: ask again where a target had no point")
    ap.add_argument("--camera_mats", default=None, help="camera_mats.json from the cameras step")
    ap.add_argument("--box_size", type=float, default=0.2)
    ap.add_argument("--no_manual", action="store_true", help="labels: ignore <out_dir>/manual_points.json")
    ap.add_argument("--out_path", default="config/target_bbox/libero_molmo.json")
    a = ap.parse_args()
    {"cameras": cameras, "dump": dump, "point": point, "labels": labels}[a.mode](a)
