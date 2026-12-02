#!/bin/zsh
# QA of a rendered video: duration, loudness, true peak, one frame every 10 s as contact sheets.
V=$1; OUT=$2; mkdir -p $OUT
echo "duration: $(ffprobe -v error -show_entries format=duration -of csv=p=0 $V)"
ffprobe -v error -select_streams v:0 -show_entries stream=width,height,r_frame_rate,codec_name -of csv=p=0 $V
ffmpeg -v info -i $V -af ebur128=peak=true -f null - 2>&1 | grep -A12 "Summary" | grep -E "I:|LRA:|Peak:"
ffmpeg -v error -y -i $V -vf "fps=1/10,scale=480:270" $OUT/t_%03d.jpg
ffmpeg -v error -y -pattern_type glob -i "$OUT/t_*.jpg" -vf "tile=4x5:padding=4:color=white" $OUT/sheet_%02d.png
ls $OUT/sheet_*
