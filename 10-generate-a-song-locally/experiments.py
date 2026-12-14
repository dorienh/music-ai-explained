"""Generate songs locally with ACE Music v1 Flash and time every stage.

Needs the official code (github.com/ACE-Music/ACE-Music-V1-Flash) installed in its own
environment with `pip install -e ".[mlx]"`, and the weights from
huggingface.co/ACE-Music/ACE-Music-V1-Flash. Set ACE_ROOT to the folder that holds
`code/`, `venv/` and `models/` (default: ~/ace-music).

Each configuration runs the same caption, lyrics, seed and length, so the only thing
that changes is the setting under test. Results go to experiments.json; every
WAV goes to ~/ace-music/clips/ (too large for the repo).

    python experiments.py            # every configuration
    python experiments.py base bits8 # only these
    python experiments.py base#2     # a repeat, stored separately
    python experiments.py base@11    # another seed
"""
import ctypes
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).parent
ROOT = Path(os.environ.get("ACE_ROOT", Path.home() / "ace-music"))
PY = ROOT / "venv" / "bin" / "python"
MODELS = ROOT / "models"
RUNS = ROOT / "runs"
CLIPS = ROOT / "clips"          # every run's WAV (large: kept out of the repo)
AUDIO = HERE / "audio"          # the few clips the article links, as MP3

# My own lyrics, written for this test, so there is nothing to clear.
CAPTION = (
    "Warm indie folk with fingerpicked acoustic guitar, upright bass and brushed drums. "
    "Soft female vocal, close and breathy in the verse, opening up with light harmonies "
    "in the chorus. Gentle, hopeful, a little wistful. Clean, intimate mix."
)
LYRICS = """[Verse 1 - Fingerpicked Guitar, Soft Female Vocal]
The kettle hums before the sun
I count the windows one by one
The street is quiet, wet and grey
I almost let you go today

[Chorus - Full Band, Light Harmonies]
But I keep a light on by the door
Like I have done the year before
If you come back the way you came
You'll find the room is still the same

[Verse 2 - Upright Bass Enters]
The radio is turned down low
It plays the songs we used to know
I write your name and wipe it clean
And wonder where the time has been

[Chorus - Full Band, Light Harmonies]
But I keep a light on by the door
Like I have done the year before
If you come back the way you came
You'll find the room is still the same

[Outro - Guitar Alone]
"""
SEED = 7
SECONDS = 90

# name: (extra arguments, extra environment)
CONFIGS = {
    "base": ([], {}),                                   # 4-bit LM, loop depth 2, drafting on
    "nodraft": (["--draft-text", "0", "--draft-music", "0"], {}),
    "bits8": (["--bits", "8"], {}),
    "depth1": ([], {"ACEMUSIC_LOOP_DEPTH": "1"}),
    "depth3": ([], {"ACEMUSIC_LOOP_DEPTH": "3"}),
    "abc": (["--abc"], {}),                             # write a score in ABC notation first
    "whole": (["--whole-song"], {}),                    # render once at the end, no streaming
    # The same knobs with the language model alone on the GPU (no DiT running beside it),
    # so the token rate measures the language model and nothing else.
    "whole_nodraft": (["--whole-song", "--draft-text", "0", "--draft-music", "0"], {}),
    "whole_bits8": (["--whole-song", "--bits", "8"], {}),
    "whole_depth1": (["--whole-song"], {"ACEMUSIC_LOOP_DEPTH": "1"}),
    "whole_depth3": (["--whole-song"], {"ACEMUSIC_LOOP_DEPTH": "3"}),
}


WORKERS = {"lm": "acemusic.backend.mlx.lm", "audio": "acemusic.backend.mlx.worker"}
_libproc = ctypes.CDLL("/usr/lib/libproc.dylib")


def phys_footprint_gb(pid):
    """macOS physical footprint of one process: what Activity Monitor calls Memory.
    On Apple silicon it includes the GPU buffers MLX allocates in unified memory."""
    buf = (ctypes.c_uint64 * 32)()                      # rusage_info_v2: 16-byte uuid, then uint64 fields
    if _libproc.proc_pid_rusage(int(pid), 2, ctypes.byref(buf)):
        return 0.0
    return buf[2 + 7] / 1e9                             # ri_phys_footprint is the 8th field after the uuid


def worker_footprints():
    """Current footprint of the language-model worker and the DiT + decoder worker."""
    ps = subprocess.run(["ps", "-A", "-o", "pid=,command="], capture_output=True, text=True).stdout
    found = {}
    for line in ps.splitlines():
        pid, _, command = line.strip().partition(" ")
        for role, module in WORKERS.items():
            if module in command:
                found[role] = found.get(role, 0) + phys_footprint_gb(pid)
    return found


def run(name):
    """Run one configuration. "base#2" repeats "base" under its own name; "base@11" uses seed 11."""
    args, env_extra = CONFIGS[name.split("#")[0].split("@")[0]]
    seed = int(name.split("@")[1].split("#")[0]) if "@" in name else SEED
    out = RUNS / name
    shutil.rmtree(out, ignore_errors=True)
    lm = MODELS / ("lm-mlx-8bit" if "--bits" in args and args[args.index("--bits") + 1] == "8" else "lm-mlx-4bit")
    cmd = [
        str(PY), "-m", "acemusic.generate",
        "--models", str(MODELS), "--target", str(lm),
        "--caption", CAPTION, "--lyrics", LYRICS,
        "--seed", str(seed), "--duration", str(SECONDS),
        "--out", str(out), "--quiet", *args,
    ]
    env = {**os.environ, **env_extra}
    peak = {"lm": 0.0, "audio": 0.0, "total": 0.0}
    done = threading.Event()

    def sample():
        while not done.is_set():
            now = worker_footprints()
            for role, gb in now.items():
                peak[role] = max(peak[role], gb)
            peak["total"] = max(peak["total"], sum(now.values()))
            time.sleep(0.5)

    threading.Thread(target=sample, daemon=True).start()
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ROOT / "code", env=env, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    done.set()
    if proc.returncode:
        print(proc.stdout[-2000:], proc.stderr[-4000:], file=sys.stderr)
        raise SystemExit(f"{name} failed")
    summary = json.loads(proc.stdout.strip().splitlines()[-1])
    session = Path(summary["session"])
    events = [json.loads(l) for l in (session / "events.jsonl").read_text().splitlines()]
    CLIPS.mkdir(exist_ok=True)
    shutil.copy(session / "music.wav", CLIPS / f"{name}.wav")
    return dict(
        name=name,
        seed=seed,
        args=args,
        env=env_extra,
        wall_seconds=wall,
        peak_footprint_gb=peak,
        music_tokens=summary["music_tokens"],
        audio_seconds=summary["samples"] / 48000,
        events=events,
    )


if __name__ == "__main__":
    names = sys.argv[1:] or list(CONFIGS)
    path = HERE / "experiments.json"
    results = json.loads(path.read_text()) if path.exists() else {}
    for n in names:
        print(f"running {n} ...", flush=True)
        r = run(n)
        results[n] = r
        path.write_text(json.dumps(results, indent=1, ensure_ascii=False))
        print(f"  {n}: {r['wall_seconds']:.1f} s wall for {r['audio_seconds']:.1f} s of audio, "
              f"{r['music_tokens']} tokens, peak {r['peak_footprint_gb']['total']:.1f} GB "
              f"(LM {r['peak_footprint_gb']['lm']:.1f}, audio {r['peak_footprint_gb']['audio']:.1f})", flush=True)
