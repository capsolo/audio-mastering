#!/usr/bin/env python3
"""
Анализ аудиотрека: формат, темп, тональность, спектральный баланс,
динамика, громкость (LUFS / LRA / True Peak).

Использование: python analyze_track.py input.wav
Зависимости: numpy librosa, ffmpeg (системный или static-ffmpeg).
"""

import json
import re
import subprocess
import sys

import numpy as np
import librosa

try:
    import static_ffmpeg
    static_ffmpeg.add_paths()
except ImportError:
    pass

NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
MAJ = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MIN = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


def main(path):
    raw = subprocess.run(
        ["ffprobe", "-v", "error", "-print_format", "json",
         "-show_format", "-show_streams", path],
        capture_output=True).stdout.decode("utf-8", errors="replace")
    meta = json.loads(raw)
    fmt = meta["format"]
    st = next(s for s in meta["streams"] if s["codec_type"] == "audio")
    print(f"Файл: {path}")
    print(f"Формат: {st['codec_name']}, {st['sample_rate']} Гц, каналов: {st['channels']}, "
          f"длительность: {float(fmt['duration']):.1f} с")
    tags = {k: v for k, v in fmt.get("tags", {}).items()
            if k.lower() in ("title", "artist", "genre", "comment")}
    if tags:
        print(f"Теги: {tags}")

    y, sr = librosa.load(path, sr=None, mono=True)
    print(f"RMS {20*np.log10(np.sqrt(np.mean(y**2))):.1f} дБFS, "
          f"пик {20*np.log10(np.abs(y).max()):.2f} dBFS")

    tempo, beats = librosa.beat.beat_track(y=y, sr=sr)
    print(f"Темп: {float(np.atleast_1d(tempo)[0]):.1f} BPM, ударных: {len(beats)}")

    chroma = librosa.feature.chroma_cqt(y=y, sr=sr).mean(axis=1)
    sc = sorted([(np.corrcoef(np.roll(MAJ, i), chroma)[0, 1], f"{NAMES[i]} major")
                 for i in range(12)] +
                [(np.corrcoef(np.roll(MIN, i), chroma)[0, 1], f"{NAMES[i]} minor")
                 for i in range(12)], reverse=True)
    print("Тональность (топ-3):", [(n, round(float(s), 3)) for s, n in sc[:3]])

    S = np.abs(librosa.stft(y, n_fft=4096))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=4096)
    E = (S**2).sum(axis=1)
    tot = E.sum()
    print("Энергия по полосам:")
    for nm, (lo, hi) in {"sub 20-60": (20, 60), "bass 60-250": (60, 250),
                         "lowmid 250-500": (250, 500), "mid 500-2k": (500, 2000),
                         "highmid 2-6k": (2000, 6000), "high 6-16k": (6000, 16000)}.items():
        m = (freqs >= lo) & (freqs < hi)
        print(f"  {nm:16s} {100*E[m].sum()/tot:5.1f}%")

    rms = librosa.feature.rms(y=y)[0]
    print(f"RMS ср. {20*np.log10(rms.mean()):.1f} дБ, пик {20*np.log10(rms.max()):.1f} дБ, "
          f"crest {20*np.log10(rms.max()/rms.mean()):.1f} дБ")
    yh, yp = librosa.effects.hpss(y)
    eh, ep = np.mean(yh**2), np.mean(yp**2)
    print(f"Гармоника {100*eh/(eh+ep):.0f}% / перкуссия {100*ep/(eh+ep):.0f}%")

    err = subprocess.run(["ffmpeg", "-i", path, "-af", "ebur128=peak=true",
                          "-f", "null", "-"],
                         capture_output=True).stderr.decode("utf-8", errors="replace")
    tail = err.split("Summary:")[-1]
    I = re.search(r"I:\s*(-?[\d.]+)\s*LUFS", tail)
    LRA = re.search(r"LRA:\s*(-?[\d.]+)\s*LU", tail)
    TP = re.findall(r"Peak:\s*(-?[\d.]+)\s*dBFS", tail)
    if I:
        tp = max(map(float, TP)) if TP else float("nan")
        print(f"Громкость: {float(I.group(1)):.1f} LUFS | "
              f"LRA {float(LRA.group(1)):.1f} LU | True Peak {tp:.2f} dBTP")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Использование: python analyze_track.py <файл>")
    main(sys.argv[1])
