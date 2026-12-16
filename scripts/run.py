"""
Launcher for all experiments.

Besides hydra overrides, accepts on/off switches for the Closer-VLA components (see src/utils/ablation_flags.py):
    python scripts/run.py --config-name=libero_phase_magnify --crop on --phase on --upscaling esrgan_x4plus
They are turned into hydra overrides, and the run name gets a matching suffix unless `name=` is given.
"""

import logging
import math
import os
import random
import sys

import hydra
import numpy as np
import pretty_errors
import torch
from omegaconf import OmegaConf, open_dict

# repo root first: an editable install of another repo's `src` package (e.g. QDepth-VLA in the qdepth env)
# would otherwise shadow this one
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils.ablation_flags import describe, split_ablation_argv, tag, to_hydra_overrides

# dummy
print(pretty_errors.__version__)

# allows arbitrary python code execution in configs using the ${eval:''} resolver
OmegaConf.register_new_resolver("eval", eval, replace=True)
OmegaConf.register_new_resolver("round_up", math.ceil)
OmegaConf.register_new_resolver("round_down", math.floor)

# add logger
log = logging.getLogger(__name__)

# use line-buffering for both stdout and stderr
sys.stdout = open(sys.stdout.fileno(), mode="w", buffering=1)
sys.stderr = open(sys.stderr.fileno(), mode="w", buffering=1)


def _main(cfg: OmegaConf):
    # resolve immediately so all the ${now:} resolvers will use the same time.
    OmegaConf.resolve(cfg)
    if "mixture" in cfg:
        log.info(f"Components: {describe(cfg)}")

    # figure out the current gpu
    multi_gpu = torch.cuda.device_count() > 1 or cfg.get("n_nodes", 1) > 1
    if multi_gpu:
        from torch.distributed import destroy_process_group, init_process_group

        def ddp_setup():
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
            init_process_group(backend="nccl")

        ddp_setup()
        gpu_id = int(os.environ["LOCAL_RANK"])
    else:
        gpu_id = 0
    with open_dict(cfg):
        cfg.gpu_id = gpu_id
        cfg.multi_gpu = multi_gpu

    # seeding
    seed = cfg.get("seed", 42)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # run agent
    cls = hydra.utils.get_class(cfg._target_)
    agent = cls(cfg)
    agent.run()

    if multi_gpu:
        destroy_process_group()


@hydra.main(
    version_base=None,
    config_path=os.path.join(os.getcwd(), "config/train"),
    config_name="bridge.yaml",
)  # defaults
def main(cfg: OmegaConf):
    _main(cfg)


def _apply_ablation_flags():
    """--crop / --phase / --upscaling -> hydra overrides (hydra itself does not accept them)"""
    flags, rest = split_ablation_argv(sys.argv[1:])
    overrides = to_hydra_overrides(flags)
    suffix = tag(flags)
    if suffix and not any(a.startswith("name=") for a in rest):
        overrides.append(
            "name=${data.train.dataset_mix}_${data.train.split}_tp${horizon_steps}_${flow_sampling}_" + suffix
        )
    sys.argv = [sys.argv[0]] + rest + overrides


if __name__ == "__main__":
    _apply_ablation_flags()
    main()
