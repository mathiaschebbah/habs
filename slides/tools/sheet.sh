#!/bin/zsh
# Contact sheets of rendered slides: tools/sheet.sh <out_prefix>  -> <out_prefix>_01.png, _02.png (12 slides each)
cd "$(dirname $0)/.." && ffmpeg -v error -y -pattern_type glob -i 'render/s*.png' -vf "scale=640:360,tile=3x4:padding=6:color=white" "${1}_%02d.png"
