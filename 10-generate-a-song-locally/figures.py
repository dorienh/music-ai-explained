"""Draws the article's figures from experiments.json. Run after experiments.py."""
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from style import plt, BLUE, ORANGE, AQUA, INK, INK2, GRID, SURF  # noqa: E402

IMG = os.path.join(HERE, "..", "..", "images", "10")
if not os.path.isdir(os.path.join(HERE, "..", "..", "images")):
    IMG = os.path.join(HERE, "out")
os.makedirs(IMG, exist_ok=True)
save = lambda fig, name: (fig.savefig(os.path.join(IMG, name), dpi=200, bbox_inches="tight"), print("wrote", name))

R = json.load(open(os.path.join(HERE, "experiments.json")))
SR, TOKENS_PER_S = 48000, 25


def runs(setting):
    return [r for n, r in R.items() if n.split("#")[0] == setting]


def finished(r):
    return next(e["elapsed"] for e in r["events"] if e["event"] == "status" and e["status"] == "complete")


def first_audio(r):
    return next(e["elapsed"] for e in r["events"] if e["event"] == "first_pcm")


def token_rate(r):
    music = next(e for e in r["events"] if e["event"] == "stage_end" and e["stage"] == "music")
    return music["music_count"] / music["seconds"]


def median_run(setting):
    rs = sorted(runs(setting), key=finished)
    return rs[len(rs) // 2]


# ---------- 1. one streamed song, stage by stage ----------
def timeline(ax, r, title):
    ev = r["events"]
    # The LM worker's own clock (seconds into the stage) is exact; the host's timestamps for
    # progress lines arrive in bursts while the audio worker is busy, so use the worker's.
    music_start = next(e["elapsed"] for e in ev if e["event"] == "lm_progress" and e["stage"] == "music")
    music = next(e for e in ev if e["event"] == "stage_end" and e["stage"] == "music")
    plan_start = next(e["elapsed"] for e in ev if e["event"] == "lm_progress")
    tok_t = [music_start] + [music_start + e["seconds"] for e in ev if e["event"] == "lm_progress" and e["stage"] == "music" and e["tokens"]]
    tok_s = [0] + [e["tokens"] / TOKENS_PER_S for e in ev if e["event"] == "lm_progress" and e["stage"] == "music" and e["tokens"]]
    tok_t.append(music_start + music["seconds"]); tok_s.append(music["music_count"] / TOKENS_PER_S)
    aud_t, aud_s = [0], [0]
    for e in ev:
        if e["event"] == "audio":
            aud_t += [e["elapsed"], e["elapsed"]]; aud_s += [aud_s[-1], e["end"] / SR]
    end = finished(r)
    aud_t.append(end); aud_s.append(aud_s[-1])
    first = first_audio(r)
    song = aud_s[-1]
    ax.axvspan(0, plan_start, color=GRID, alpha=0.6, lw=0)
    ax.plot(tok_t, tok_s, color=ORANGE, label="Music written by the language model")
    ax.plot(aud_t, aud_s, color=BLUE, label="Audio rendered by the DiT and decoder")
    ax.plot([first, first + song], [0, song], color=INK2, ls="--", lw=1.3, label="A listener pressing play at first audio")
    ax.scatter([first], [0], color=INK, zorder=5, s=30)
    ax.annotate(f"first audio at {first:.0f} s", (first, 0), (first + 3, song * 0.06), fontsize=9, color=INK)
    # Shade where the dashed listener has caught up with the rendered audio: playback pauses.
    pos, avail, stall = 0.0, 0.0, 0.0
    for e in ev:
        if e["event"] == "audio":
            play = e["elapsed"] - first - stall
            if play > avail:
                ax.axvspan(e["elapsed"] - (play - avail), e["elapsed"], color=ORANGE, alpha=0.18, lw=0)
                stall += play - avail
            avail = e["end"] / SR
    if stall:
        ax.text(0.98, 0.04, f"shaded: playback waits {stall:.1f} s in total", transform=ax.transAxes,
                ha="right", fontsize=9, color=INK2)
    ax.set_xlim(0, 125); ax.set_ylim(0, song * 1.03)
    ax.set_xlabel("Wall-clock time since the request (s)"); ax.set_ylabel("Seconds of song")
    ax.set_title(title, loc="left", fontsize=11, color=INK)


fig, axes = plt.subplots(1, 2, figsize=(12, 4.3), sharey=True)
timeline(axes[0], median_run("base"), "Streaming (the default)")
timeline(axes[1], median_run("whole"), "Whole song, rendered at the end")
axes[1].set_ylabel("")
axes[1].legend(frameon=False, loc="upper right", fontsize=9)
fig.tight_layout(); save(fig, "fig_timeline.png")

# ---------- 2. language-model speed for each setting, alone on the GPU ----------
settings = [
    ("whole_depth1", "Recurrent block once (depth 1)"),
    ("whole", "Twice, the default (depth 2)"),
    ("whole_depth3", "Three times (depth 3)"),
    ("whole_bits8", "Default, 8-bit weights"),
    ("whole_nodraft", "Default, draft model off"),
]
fig, ax = plt.subplots(figsize=(9.5, 3.4))
for i, (key, label) in enumerate(settings):
    rates = [token_rate(r) for r in runs(key)]
    m = st.median(rates)
    ax.barh(i, m, height=0.6, color=ORANGE if key == "whole" else BLUE)
    ax.plot([min(rates), max(rates)], [i, i], color=INK, lw=1.2)
    ax.text(max(rates) + 4, i, f"{m:.0f} tokens/s  ({m / TOKENS_PER_S:.1f}x real time)", va="center", fontsize=9.5)
ax.axvline(TOKENS_PER_S, color=INK2, ls="--", lw=1.2)
ax.text(TOKENS_PER_S + 3, len(settings) - 0.45, "25 tokens/s = real time", fontsize=9, color=INK2)
ax.set_yticks(range(len(settings))); ax.set_yticklabels([s[1] for s in settings]); ax.invert_yaxis()
ax.grid(axis="y", visible=False); ax.set_xlim(0, 330); ax.set_xlabel("Music tokens per second (median; line = range of runs)")
fig.tight_layout(); save(fig, "fig_lm_speed.png")

# ---------- 3. where the time goes in a whole-song run ----------
r = median_run("whole")
ev = r["events"]
se = [e for e in ev if e["event"] == "stage_end"]
parts = [
    ("Loading and start-up", next(e["elapsed"] for e in ev if e["event"] == "lm_progress"), GRID),
    ("Plan (text)", sum(e["seconds"] for e in se if e["stage"] == "plan"), AQUA),
    ("Music tokens", next(e["seconds"] for e in se if e["stage"] == "music"), ORANGE),
    ("DiT", sum(e["seconds"] for e in ev if e["event"] == "dit"), BLUE),
    ("Audio decoder", sum(e["seconds"] for e in ev if e["event"] == "decoder"), "#7fb0ea"),
]
fig, ax = plt.subplots(figsize=(11, 2.3))
left = 0
for name, sec, colour in parts:
    ax.barh(0, sec, left=left, color=colour, height=0.55, edgecolor=SURF, linewidth=2)
    if sec > 6:
        ax.text(left + sec / 2, 0, f"{name}\n{sec:.0f} s", ha="center", va="center", fontsize=9, color=INK)
    else:
        ax.annotate(f"{name}: {sec:.0f} s", (left + sec / 2, 0.28), (left + sec / 2, 0.55 if name.startswith("Plan") else 0.75),
                    ha="center", fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    left += sec
ax.set_yticks([]); ax.grid(False); ax.set_xlim(0, left); ax.set_ylim(-0.4, 0.95); ax.set_xlabel("Seconds, for 90 s of song (whole-song mode, median run)")
for s in ("left",):
    ax.spines[s].set_visible(False)
fig.tight_layout(); save(fig, "fig_time_split.png")
