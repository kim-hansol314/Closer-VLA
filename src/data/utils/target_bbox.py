"""
Per-episode target (placement location) bounding boxes for the magnify expert.

Boxes are produced offline and stored in a json file keyed by a hash of the episode's first primary image (the
encoded bytes as stored in the RLDS dataset), so no dataset rewrite is needed. The key must be computed on the same
dataset (e.g., the resize_224 version) used for training.

json format:
{
    "dataset": "libero_dataset",
    "episodes": {"<episode key>": {...}},
}
An episode entry is either
    {"bbox": [x0, y0, x1, y1], ...}                       one box for the whole episode (scripts/data/annotate_target_bbox.py)
or, from scripts/data/annotate_molmo_targets.py, per step:
    {"bboxes": [[x0, y0, x1, y1], ...],                   one box per target (e.g., left plate, then right plate)
     "target_index": [k_0, ..., k_{T-1}],                 which box is active at each step
     "target_dist": [d_0, ..., d_{T-1}],                  horizontal EE distance (m) to the active target's
                                                          reference point, used for distance phase labels
     "segment": [s_0, ..., s_{T-1}], ...}                 index of the release ending each step's segment, -1 if
                                                          no release follows (phase latch)
Boxes are normalized to [0, 1]; episodes without a target are omitted (full image, invalid).
"""

import json
from typing import Dict

import numpy as np
import tensorflow as tf


def episode_key(first_image: tf.Tensor) -> tf.Tensor:
    """int64 hash of an episode's first image (encoded bytes or raw uint8)"""
    if first_image.dtype != tf.string:
        first_image = tf.io.serialize_tensor(first_image)
    return tf.strings.to_hash_bucket_fast(first_image, 2**62)


def load_target_bbox_table(path: str) -> Dict[str, tf.Tensor]:
    """Flattens the json into tensors; per-step arrays of every episode are concatenated and indexed by offsets."""
    with tf.io.gfile.GFile(path, "r") as f:
        episodes = json.load(f)["episodes"]
    if not episodes:
        raise ValueError(f"No target boxes found in {path}")
    keys, box_offsets, step_offsets, step_lens = [], [], [], []
    boxes, target_index, target_dist, segment = [], [], [], []
    for k, v in episodes.items():
        keys.append(int(k))
        ep_boxes = v["bboxes"] if "bboxes" in v else [v["bbox"]]
        box_offsets.append(len(boxes))
        boxes += ep_boxes
        step_offsets.append(len(target_index))
        if "target_index" in v:  # per step
            target_index += v["target_index"]
            target_dist += v.get("target_dist", [np.inf] * len(v["target_index"]))
            segment += v.get("segment", [-1] * len(v["target_index"]))
            step_lens.append(len(v["target_index"]))
        else:  # one box for every step
            step_lens.append(-1)
    table = tf.lookup.StaticHashTable(
        tf.lookup.KeyValueTensorInitializer(
            tf.constant(keys, dtype=tf.int64),
            tf.range(len(keys), dtype=tf.int32),
        ),
        default_value=-1,
    )
    return {
        "table": table,
        "boxes": tf.constant(boxes, dtype=tf.float32),
        "box_offsets": tf.constant(box_offsets, dtype=tf.int32),
        "step_offsets": tf.constant(step_offsets, dtype=tf.int32),
        "step_lens": tf.constant(step_lens, dtype=tf.int32),
        "target_index": tf.constant(target_index or [0], dtype=tf.int32),
        "target_dist": tf.constant(target_dist or [np.inf], dtype=tf.float32),
        "segment": tf.constant(segment or [-1], dtype=tf.int32),
    }


def lookup_target_bbox(table: Dict[str, tf.Tensor], first_image: tf.Tensor, traj_len: tf.Tensor):
    """
    Returns, for one trajectory:
        box    [traj_len, 4]  active target box per step (full image if missing)
        valid  [traj_len]     whether a box was annotated
        dist   [traj_len]     horizontal EE distance (m) to the active target (inf if unknown)
        seg    [traj_len]     index of the release ending each step's segment (-1: none follows, or unknown)
    Per-step annotations whose length does not match the trajectory are ignored (treated as missing).
    """
    idx = table["table"].lookup(episode_key(first_image))
    found = idx >= 0
    i = tf.maximum(idx, 0)
    step_len = table["step_lens"][i]
    per_step = found & tf.equal(step_len, traj_len)
    valid = found & (tf.equal(step_len, -1) | per_step)

    def per_step_fn():
        start = table["step_offsets"][i]
        k = table["target_index"][start : start + traj_len]
        d = table["target_dist"][start : start + traj_len]
        s = table["segment"][start : start + traj_len]
        return k, d, s

    def single_fn():
        return tf.zeros([traj_len], tf.int32), tf.fill([traj_len], np.inf), tf.fill([traj_len], -1)

    k, dist, seg = tf.cond(per_step, per_step_fn, single_fn)
    box = tf.gather(table["boxes"], table["box_offsets"][i] + k)
    box = tf.where(valid, box, tf.constant([[0.0, 0.0, 1.0, 1.0]]))
    dist = tf.where(valid, tf.cast(dist, tf.float32), tf.fill([traj_len], np.inf))
    return box, tf.repeat(valid, traj_len), dist, seg
