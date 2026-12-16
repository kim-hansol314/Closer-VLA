"""
Expose a LIBERO RLDS dataset under the name the training code expects (`libero_dataset`) and resize it to 224.

The OXE config reads `tfds.builder("libero_dataset", data_dir=$VLA_DATA_DIR/resize_224)`, so every source
(libero_90, libero_goal_no_noops, ...) gets its own data dir, as in the original QDepth-VLA setup:

    <out_root>/libero_dataset/1.0.0          renamed view of the source (symlinked shards, no copy)
    <out_root>/resize_224/libero_dataset/1.0.0   224x224 jpeg version used for training

    python scripts/data/prepare_libero_rlds.py \
        --src /home/kist/openvla-oft-revision/datasets/rlds/libero_goal_no_noops/1.0.0 \
        --out_root /home/kist/vla_data/libero_goal
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

NAME = "libero_dataset"


def make_renamed_view(src: Path, out_root: Path) -> Path:
    info = json.loads((src / "dataset_info.json").read_text())
    old = info["name"]
    dst = out_root / NAME / info.get("version", "1.0.0")
    dst.mkdir(parents=True, exist_ok=True)
    info["name"] = NAME
    (dst / "dataset_info.json").write_text(json.dumps(info, indent=2))
    for f in src.iterdir():
        if f.name == "dataset_info.json":
            continue
        m = re.match(rf"^{re.escape(old)}-(.*)$", f.name)
        target = dst / (f"{NAME}-{m.group(1)}" if m else f.name)
        if not target.exists():
            os.symlink(f.resolve(), target)
    print(f"view: {old} -> {dst} ({len(list(dst.iterdir()))} files)")
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="source dir containing dataset_info.json (…/1.0.0)")
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--n_workers", type=int, default=10)
    ap.add_argument("--max_episodes_in_memory", type=int, default=100)
    ap.add_argument("--skip_resize", action="store_true")
    args = ap.parse_args()

    out_root = Path(args.out_root)
    make_renamed_view(Path(args.src), out_root)
    if args.skip_resize:
        return
    cmd = [sys.executable, "scripts/data/modify_rlds_dataset.py", f"--dataset={NAME}",
           f"--data_dir={out_root}", f"--target_dir={out_root / 'resize_224'}",
           "--mods=resize_and_jpeg_encode", f"--n_workers={args.n_workers}",
           f"--max_episodes_in_memory={args.max_episodes_in_memory}"]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
