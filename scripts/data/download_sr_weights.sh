#!/bin/bash
# Super-resolution weights for magnify crop upscaling (--upscaling), saved to checkpoints/sr by default.
#   bash scripts/data/download_sr_weights.sh [out_dir] [model ...]
# models: esrgan_x2plus esrgan_x4plus general_x4v3 swinir_m_x2 swinir_m_x4 (default: all)
set -e
OUT=${1:-checkpoints/sr}
shift || true
declare -A URLS=(
  [esrgan_x2plus]=https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.1/RealESRGAN_x2plus.pth
  [esrgan_x4plus]=https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth
  [general_x4v3]=https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth
  [swinir_m_x2]=https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth
  [swinir_m_x4]=https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth
)
MODELS=("$@")
[ ${#MODELS[@]} -eq 0 ] && MODELS=("${!URLS[@]}")
mkdir -p "$OUT"
for m in "${MODELS[@]}"; do
  url=${URLS[$m]}
  [ -z "$url" ] && { echo "unknown model $m"; exit 1; }
  f="$OUT/$(basename "$url")"
  if [ -s "$f" ]; then echo "exists $f"; else wget -q -O "$f" "$url" && echo "saved $f"; fi
done
