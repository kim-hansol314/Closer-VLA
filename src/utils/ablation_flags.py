"""
On/off switches for the Closer-VLA components, shared by training (scripts/run.py) and evaluation
(scripts/eval_libero.py) so both build the same model.

    --crop {on,off}        magnify expert (zoomed crop of the place target)
    --phase {on,off}       phase expert; off -> the crop is always attended (no gating)
    --upscaling METHOD     how the crop is enlarged to 224: bilinear (default), bicubic, or an SR model

Training example:
    python scripts/run.py --config-name=libero_phase_magnify --crop on --phase on --upscaling esrgan_x4plus
"""

import argparse
from typing import List, Tuple

from omegaconf import DictConfig, OmegaConf, open_dict

from src.model.vla.upscale import METHODS as UPSCALE_METHODS

ON_OFF = ("on", "off")


def add_ablation_args(parser: argparse.ArgumentParser, prefix: str = "--") -> argparse.ArgumentParser:
    parser.add_argument(f"{prefix}crop", choices=ON_OFF, default=None,
                        help="magnify expert with the place-target crop (default: as in the config)")
    parser.add_argument(f"{prefix}phase", choices=ON_OFF, default=None,
                        help="phase expert gating the crop; off attends the crop at every step")
    parser.add_argument(f"{prefix}upscaling", choices=UPSCALE_METHODS, default=None,
                        help="crop upscaling to the SigLIP input size")
    return parser


def split_ablation_argv(argv: List[str]) -> Tuple[argparse.Namespace, List[str]]:
    """Parse the ablation flags out of argv; returns them and the remaining (hydra) arguments."""
    parser = add_ablation_args(argparse.ArgumentParser(add_help=False, allow_abbrev=False))
    return parser.parse_known_args(argv)


def check(args: argparse.Namespace) -> None:
    if args.crop == "off" and args.upscaling not in (None, "bilinear"):
        raise ValueError("--upscaling only applies to the crop; it has no effect with --crop off")


def tag(args: argparse.Namespace) -> str:
    """Short run-name suffix, e.g. 'crop-on_phase-on_up-esrgan_x4plus'; empty if no flag is given."""
    parts = []
    if args.crop is not None:
        parts.append(f"crop-{args.crop}")
    if args.phase is not None:
        parts.append(f"phase-{args.phase}")
    if args.upscaling is not None and args.crop != "off":
        parts.append(f"up-{args.upscaling}")
    return "_".join(parts)


def to_hydra_overrides(args: argparse.Namespace) -> List[str]:
    """Hydra command-line overrides for the training config (config/train/libero_phase_magnify.yaml)."""
    check(args)
    overrides = []
    if args.crop == "off":
        overrides += ["~mixture.magnify", "data.train.target_bbox_path=null"]
    if args.phase == "off":
        overrides += ["~mixture.phase", "data.train.phase_labels=null",
                      "magnify.gate_mode=always", "magnify.inference_gate=always"]
    if args.upscaling is not None:
        overrides.append(f"magnify.upscale={args.upscaling}")
    return overrides


def apply_to_cfg(cfg: DictConfig, args: argparse.Namespace) -> DictConfig:
    """Same switches applied to an already loaded config (evaluation)."""
    check(args)
    with open_dict(cfg):
        if args.crop == "off" and "magnify" in cfg.mixture:
            del cfg.mixture["magnify"]
        if args.phase == "off":
            if "phase" in cfg.mixture:
                del cfg.mixture["phase"]
            if "magnify" in cfg:
                cfg.magnify.gate_mode = "always"
                cfg.magnify.inference_gate = "always"
        if args.upscaling is not None and "magnify" in cfg:
            cfg.magnify.upscale = args.upscaling
    return cfg


def describe(cfg: DictConfig) -> str:
    crop = "magnify" in cfg.mixture
    phase = "phase" in cfg.mixture
    up = OmegaConf.select(cfg, "magnify.upscale", default="bilinear") if crop else "-"
    return f"crop={'on' if crop else 'off'} phase={'on' if phase else 'off'} upscaling={up}"
