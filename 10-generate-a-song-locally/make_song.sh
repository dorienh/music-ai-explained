#!/bin/sh
# Make one song locally with ACE Music v1 Flash.
#   ./make_song.sh "description of the song" [lyrics.txt] [seconds]
# The song is written to ~/ace-music/songs/<session>/music.wav

ACE="$HOME/ace-music"
CAPTION="${1:?give a description, e.g. \"warm jazz piano trio, brushed drums\"}"
LYRICS_FILE="$2"            # optional; leave out for an instrumental
SECONDS_LONG="${3:-}"       # optional; leave out and the model picks the length (max 600)

LYRICS=""
[ -n "$LYRICS_FILE" ] && LYRICS="$(cat "$LYRICS_FILE")"

cd "$ACE/code" || exit 1
"$ACE/venv/bin/python" -m acemusic.generate \
  --models "$ACE/models" \
  --target "$ACE/models/lm-mlx-4bit" \
  --caption "$CAPTION" \
  --lyrics "$LYRICS" \
  ${SECONDS_LONG:+--duration "$SECONDS_LONG"} \
  --out "$ACE/songs" \
  --quiet
