#!/bin/sh
# Download the Apple-silicon set of ACE Music v1 Flash weights (about 11 GB) into ~/ace-music/models.
# Uses curl with resume (-C -), four files at a time, retrying stalled files. I used this because
# `hf download` stalled at 0 bytes per second on my connection; try that first if you prefer:
#   hf download ACE-Music/ACE-Music-V1-Flash --local-dir models \
#     --include config.json "lm-mlx-4bit/*" "drafter/*" "dit/*" "decoder/*"
set -e
DEST="${ACE_ROOT:-$HOME/ace-music}/models"
REPO="https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/resolve/main"
API="https://huggingface.co/api/models/ACE-Music/ACE-Music-V1-Flash/tree/main?recursive=true"
mkdir -p "$DEST" && cd "$DEST"

curl -s "$API" | python3 -c '
import json, sys
want = ("lm-mlx-4bit/", "drafter/", "dit/", "decoder/")
for f in json.load(sys.stdin):
    if f["type"] == "file" and (f["path"] in ("config.json", "LICENSE") or f["path"].startswith(want)):
        print(f["path"])' > files.txt

get() {
  f="$1"; mkdir -p "$(dirname "$f")"
  for i in 1 2 3 4 5 6 7 8; do
    curl -sSL --fail -C - --speed-limit 50000 --speed-time 60 -o "$f" "$REPO/$f" && { echo "OK $f"; return 0; }
    sleep 5
  done
  echo "FAILED $f"
}
while read -r f; do get "$f" & while [ "$(jobs -r | wc -l)" -ge 4 ]; do sleep 1; done; done < files.txt
wait
echo "done: $(du -sh "$DEST" | cut -f1) in $DEST"
