#!/usr/bin/env python3
"""Находит яркие моменты в VOD Twitch (по звуку и чату) и режет вертикальные клипы 9:16."""
import glob
import json
import os
import subprocess
import sys

import numpy as np

STEP = 0.5          # секунд на один отсчёт
PRE, POST = 12, 10  # секунд клипа до пика и после него
MIN_GAP = 60        # минимум отсчётов (30 с) между двумя моментами

FILTERS = {
    "center": "[0:v]crop=ih*9/16:ih,scale=1080:1920[v]",
    "blur": (
        "[0:v]split[a][b];"
        "[a]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,boxblur=40:4[bg];"
        "[b]scale=1080:-2[fg];"
        "[bg][fg]overlay=(W-w)/2:(H-h)/2[v]"
    ),
}


def run(*cmd):
    subprocess.run(cmd, check=True)


def ratio(sig, smooth, win=90):
    """Во сколько раз сигнал выше обычного уровня вокруг (±win отсчётов)."""
    sm = np.convolve(sig, np.ones(smooth) / smooth, mode="same")
    pad = np.pad(sig, (win, win), mode="edge")
    base = np.median(np.lib.stride_tricks.sliding_window_view(pad, 2 * win + 1), axis=1)
    return sm / (base + sig.mean() * 0.3 + 1e-6)


def audio_signal(url):
    for f in glob.glob("audio.*"):
        os.remove(f)
    run("yt-dlp", "-f", "Audio_Only/ba/worst", "-o", "audio.%(ext)s", url)
    path = glob.glob("audio.*")[0]
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", path, "-ac", "1", "-ar", "8000", "-f", "s16le", "-"],
        check=True, capture_output=True,
    ).stdout
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768
    k = int(8000 * STEP)
    n = len(x) // k
    return np.sqrt((x[: n * k].reshape(n, k) ** 2).mean(axis=1))


def chat_signal(n):
    if not os.path.exists("chat.json"):
        return None
    try:
        t = np.array([c["content_offset_seconds"] for c in json.load(open("chat.json"))["comments"]])
    except Exception:
        return None
    if len(t) < 50:
        return None
    idx = np.clip((t / STEP).astype(int), 0, n - 1)
    return np.bincount(idx, minlength=n).astype(np.float32)


def score(rms, chat):
    a = ratio(rms, 4)
    a[rms < np.median(rms)] = 0  # тишина не считается моментом
    if chat is None:
        return a
    return a + 1.5 * np.clip(ratio(chat, 20) - 1, 0, 8)


def pick(sc, count):
    out = []
    for b in np.argsort(-sc):
        if len(out) >= count or sc[b] < 1.5:
            break
        if all(abs(b - p) >= MIN_GAP for p in out):
            out.append(int(b))
    return sorted(out)


def cut(url, i, t, layout):
    s, e = max(0, t - PRE), t + POST
    for f in glob.glob(f"raw{i}.*"):
        os.remove(f)
    run("yt-dlp", "-f", "best[height<=1080]/best", "--download-sections", f"*{s:.0f}-{e:.0f}",
        "--force-keyframes-at-cuts", "-o", f"raw{i}.%(ext)s", url)
    src = glob.glob(f"raw{i}.*")[0]
    out = f"out/clip_{i:02d}_{int(t) // 60}m{int(t) % 60:02d}s.mp4"
    run("ffmpeg", "-y", "-v", "error", "-i", src, "-filter_complex", FILTERS[layout],
        "-map", "[v]", "-map", "0:a?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "21",
        "-c:a", "aac", "-movflags", "+faststart", out)
    os.remove(src)


def main():
    url, count, layout = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    if layout not in FILTERS:
        layout = "blur"
    os.makedirs("out", exist_ok=True)
    rms = audio_signal(url)
    chat = chat_signal(len(rms))
    print("Чат:", "есть" if chat is not None else "нет, ищу только по звуку")
    peaks = pick(score(rms, chat), count)
    if not peaks:
        print("Ярких моментов не нашлось.")
    lines = []
    for i, b in enumerate(peaks, 1):
        t = b * STEP
        lines.append(f"{i:02d}  {int(t // 3600)}:{int(t % 3600 // 60):02d}:{int(t % 60):02d}")
        try:
            cut(url, i, t, layout)
        except Exception as ex:
            print("Не вышло вырезать момент", i, ex)
    with open("out/moments.txt", "w") as f:
        f.write("\n".join(lines))


if __name__ == "__main__":
    main()
