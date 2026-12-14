# Generating a song locally with ACE Music v1 Flash

Code for the article *I Generated a Full Song With Vocals on My Laptop*.

ACE Music v1 Flash runs in its own Python environment, outside this repository, because its weights are 11 GB:

```sh
mkdir -p ~/ace-music && cd ~/ace-music
git clone --depth 1 https://github.com/ACE-Music/ACE-Music-V1-Flash.git code
python3 -m venv venv && venv/bin/pip install -e "./code[mlx]"
sh /path/to/this/folder/download_weights.sh        # or: hf download (see the script)
```

| File | What it does |
|---|---|
| `make_song.sh` | One song from a description, optional lyrics file and length |
| `download_weights.sh` | Resumable download of the Apple-silicon weights |
| `experiments.py` | Runs each setting (loop depth, draft model, 8-bit, streaming vs whole song, score first) and records timings and memory to `experiments.json`; WAVs go to `~/ace-music/clips/` |
| `lyric_check.py` | Separates the vocal with HTDemucs, transcribes it with Whisper, scores word error rate against the lyrics (`lyric_check.json`); runs in this repository's environment |
| `figures.py` | Draws the article's figures from `experiments.json` |
| `abc_score.abc`, `plan_example.json` | The score and the plan the model wrote for the article's song |
| `audio/` | The six clips the article links, as MP3 |

Measured on an Apple M3 Max with 64 GB, macOS 27.2.1, MLX 0.32.5, mlx-lm 0.32.2, ACE Music code at commit f2a5da7 and weights downloaded on 14 December 2026. `experiments_pilot.json` holds the first round of runs, kept for reference; the article uses `experiments.json`.

The weights are under the ACE Music v1 Flash Community License: https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE
