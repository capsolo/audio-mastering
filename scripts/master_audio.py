#!/usr/bin/env python3
"""
Мастеринг аудио для трансляции на любые устройства.

Использование:
    python master_audio.py input.wav -o out/ [--preset club|monitor]
                           [--lufs -9.5] [--tp -1.0] [--bitrate 320k]
                           [--ab] [--plot]

Пресеты:
    club    — громкий клубный/конкурсный мастер (по умолчанию, -9.5 LUFS)
    monitor — точный образ в фокусе мониторов, живая динамика (-12 LUFS)

Зависимости: numpy scipy soundfile pedalboard (librosa/matplotlib только
для --ab/--plot), ffmpeg (системный или через пакет static-ffmpeg).
"""

import argparse
import json
import os
import re
import subprocess

import numpy as np
import soundfile as sf
from scipy import signal
from pedalboard import (
    Pedalboard, HighpassFilter, PeakFilter, LowShelfFilter,
    HighShelfFilter, Compressor, Reverb, Limiter,
)

try:
    import static_ffmpeg
    static_ffmpeg.add_paths()
except ImportError:
    pass

# Пресеты: club — клуб/конкурс, monitor — фокус мониторов, bass — глубокий бас
PRESETS = {
    "club": dict(
        lufs=-9.5, sub_cut=110, harm_drive=5.0, harm_mix=0.07,
        sub_comp=(-14.0, 3.0), up_comp=(-16.0, 2.0),
        low_shelf=None,
        eq=[(260.0, -2.2, 1.0), (800.0, 1.2, 0.9), (2800.0, 2.2, 0.9),
            (7000.0, -1.2, 1.5)],
        air_hz=11000.0, air_db=2.8,
        glue=(-15.0, 1.8, 12.0, 150.0),
        reverb=(0.26, 0.7, 0.85, 0.05),
        mid_side_gain=None, hi_side_gain=1.3,
        exciter=False, wide_side_gain=None,
        sat_drive=1.2, pre_limiter_gain=1.0, limiter_release=90.0,
    ),
    "monitor": dict(
        lufs=-12.0, sub_cut=100, harm_drive=4.0, harm_mix=0.05,
        sub_comp=(-12.0, 2.0), up_comp=None,
        low_shelf=None,
        eq=[(250.0, -1.5, 1.0), (2500.0, 1.2, 0.9), (7000.0, -0.8, 1.5)],
        air_hz=12000.0, air_db=1.5,
        glue=(-12.0, 1.5, 20.0, 180.0),
        reverb=(0.20, 0.75, 0.8, 0.03),
        mid_side_gain=0.9, hi_side_gain=1.15,
        exciter=False, wide_side_gain=None,
        sat_drive=1.1, pre_limiter_gain=0.5, limiter_release=100.0,
    ),
    "bass": dict(
        lufs=-9.5, sub_cut=110, harm_drive=5.0, harm_mix=0.09,
        sub_comp=(-14.0, 3.0), up_comp=(-16.0, 2.0),
        low_shelf=(65.0, 2.0),
        eq=[(260.0, -2.2, 1.0), (800.0, 1.2, 0.9), (2800.0, 2.2, 0.9),
            (7000.0, -1.2, 1.5)],
        air_hz=11000.0, air_db=2.8,
        glue=(-15.0, 1.8, 12.0, 150.0),
        reverb=(0.26, 0.7, 0.85, 0.05),
        mid_side_gain=None, hi_side_gain=1.3,
        exciter=False, wide_side_gain=None,
        sat_drive=1.2, pre_limiter_gain=1.0, limiter_release=90.0,
    ),
    "air": dict(
        lufs=-10.5, sub_cut=110, harm_drive=5.0, harm_mix=0.07,
        sub_comp=(-14.0, 3.0), up_comp=(-16.0, 2.0),
        low_shelf=None,
        eq=[(260.0, -2.0, 1.0), (3000.0, 1.5, 0.9), (7000.0, -1.0, 1.5)],
        air_hz=12000.0, air_db=3.0,
        glue=(-15.0, 1.8, 12.0, 150.0),
        reverb=(0.22, 0.72, 0.85, 0.04),
        mid_side_gain=None, hi_side_gain=1.5,
        exciter=True, wide_side_gain=1.25,
        sat_drive=1.2, pre_limiter_gain=0.5, limiter_release=90.0,
    ),
}


# ------------------------------------------------------------- helpers ----
def run_ffmpeg(args):
    """Запуск ffmpeg с безопасным декодированием вывода (UTF-8 теги)."""
    return subprocess.run(args, capture_output=True).stderr.decode(
        "utf-8", errors="replace")


def probe_sr(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=sample_rate", "-of", "json", path],
        capture_output=True).stdout.decode("utf-8", errors="replace")
    return int(json.loads(out)["streams"][0]["sample_rate"])


def load_stereo(path, sr):
    """Декодирование через ffmpeg в float32 (n, 2)."""
    cmd = ["ffmpeg", "-v", "error", "-i", path,
           "-f", "f32le", "-acodec", "pcm_f32le", "-ac", "2", "-ar", str(sr), "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).reshape(-1, 2).copy()


def loudness(path):
    tail = run_ffmpeg(["ffmpeg", "-i", path, "-af", "ebur128=peak=true",
                       "-f", "null", "-"]).split("Summary:")[-1]
    I = float(re.search(r"I:\s*(-?[\d.]+)\s*LUFS", tail).group(1))
    LRA = float(re.search(r"LRA:\s*(-?[\d.]+)\s*LU", tail).group(1))
    TP = max(map(float, re.findall(r"Peak:\s*(-?[\d.]+)\s*dBFS", tail)))
    return I, LRA, TP


# --------------------------------------------------------------- master ----
def master(x, sr, preset="club"):
    """Цепочка мастеринга. x: (n, 2) float32. Возвращает (n, 2)."""
    P = PRESETS[preset]

    def filt(sig, sos):
        return signal.sosfiltfilt(sos, sig, axis=0)

    def comp_band(b, thr, ratio):
        n_env = int(sr * 0.01)
        env = np.sqrt(signal.convolve((b**2).mean(axis=1),
                                      np.ones(n_env)/n_env, mode="same"))
        over = np.maximum(20*np.log10(env + 1e-9) - thr, 0.0)
        gain = 10**(-(over * (1 - 1/ratio))/20)
        b_, a_ = signal.butter(1, 8, fs=sr)
        return b * signal.filtfilt(b_, a_, gain)[:, None]

    # 1. Моно-саб — стабильный низ на любой системе
    sos_sub = signal.butter(4, P["sub_cut"], btype="low", fs=sr, output="sos")
    low = filt(x, sos_sub)
    x = low.mean(axis=1, keepdims=True) + (x - low)

    # 2. Психоакустические гармоники баса (низ слышен на малых динамиках)
    sab = filt(x.mean(axis=1), signal.butter(4, 90, "low", fs=sr, output="sos"))
    harm = np.tanh(sab * P["harm_drive"])
    harm = filt(harm, signal.butter(4, [90, 400], "band", fs=sr, output="sos"))
    harm -= harm.mean()
    harm /= (np.abs(harm).max() + 1e-9)
    x = x + P["harm_mix"] * harm[:, None] * np.abs(x).max()

    # 3. Многополосный контроль низа
    sub_band = filt(x, sos_sub)
    rest = x - sub_band
    if P["up_comp"]:
        sos_up = signal.butter(4, [P["sub_cut"], 250], "band", fs=sr, output="sos")
        up_band = filt(x, sos_up)
        rest = rest - up_band
        x = comp_band(up_band, *P["up_comp"])
    else:
        x = 0.0
    x = x + comp_band(sub_band, *P["sub_comp"]) + rest

    # 4. Тональный EQ
    eq_stages = [HighpassFilter(cutoff_frequency_hz=24.0)]
    if P["low_shelf"]:
        eq_stages.append(LowShelfFilter(cutoff_frequency_hz=P["low_shelf"][0],
                                        gain_db=P["low_shelf"][1]))
    eq_stages += [PeakFilter(cutoff_frequency_hz=hz, gain_db=db, q=q)
                  for hz, db, q in P["eq"]]
    eq_stages.append(HighShelfFilter(cutoff_frequency_hz=P["air_hz"],
                                     gain_db=P["air_db"]))
    x = Pedalboard(eq_stages)(x, sr)

    # 4b. Эксайтер высоких и широкая стереобаза (пресет air)
    hi_done = False
    if P["exciter"]:
        exc_src = filt(x, signal.butter(4, [5000, 10000], "band", fs=sr, output="sos"))
        exc = np.tanh(exc_src * 3.0)
        exc = filt(exc, signal.butter(4, [10000, 18000], "band", fs=sr, output="sos"))
        exc /= (np.abs(exc).max() + 1e-9)
        x = x + 0.05 * exc * np.abs(x).max()
    if P["wide_side_gain"]:
        sos_wide = signal.butter(4, 250, "high", fs=sr, output="sos")
        wide = filt(x, sos_wide)
        mw = (wide[:, 0] + wide[:, 1]) / 2
        sw = (wide[:, 0] - wide[:, 1]) / 2 * P["wide_side_gain"]
        x = (x - wide) + np.stack([mw + sw, mw - sw], axis=1)
    if P["exciter"]:
        sos_hi0 = signal.butter(4, 6000, "high", fs=sr, output="sos")
        hi0 = filt(x, sos_hi0)
        m0 = (hi0[:, 0] + hi0[:, 1]) / 2
        s0 = (hi0[:, 0] - hi0[:, 1]) / 2 * P["hi_side_gain"]
        x = (x - hi0) + np.stack([m0 + s0, m0 - s0], axis=1)
        hi_done = True

    # 5. Клеящая компрессия
    thr, ratio, atk, rel = P["glue"]
    x = Pedalboard([Compressor(threshold_db=thr, ratio=ratio,
                               attack_ms=atk, release_ms=rel)])(x, sr)

    # 6. Реверб-сэнд только в полосе 300–5000 Гц (низ не размывается)
    room, damp, width, mix = P["reverb"]
    send = filt(x, signal.butter(4, [300, 5000], "band", fs=sr, output="sos"))
    wet = Pedalboard([Reverb(room_size=room, damping=damp, wet_level=1.0,
                             dry_level=0.0, width=width)])(send, sr)
    x = x + mix * wet

    # 7. Образ: (monitor) укрепление центра в середине + ширина на верхах
    if P["mid_side_gain"]:
        sos_mid = signal.butter(4, [200, 4000], "band", fs=sr, output="sos")
        midband = filt(x, sos_mid)
        m = (midband[:, 0] + midband[:, 1]) / 2
        s = (midband[:, 0] - midband[:, 1]) / 2 * P["mid_side_gain"]
        x = (x - midband) + np.stack([m + s, m - s], axis=1)

    sos_hi = signal.butter(4, 6000, "high", fs=sr, output="sos")
    if not hi_done:
        hi = filt(x, sos_hi)
        m2 = (hi[:, 0] + hi[:, 1]) / 2
        s2 = (hi[:, 0] - hi[:, 1]) / 2 * P["hi_side_gain"]
        x = (x - hi) + np.stack([m2 + s2, m2 - s2], axis=1)

    # 8. Мягкая сатурация + лимитер
    x = np.tanh(x * P["sat_drive"]) / np.tanh(P["sat_drive"])
    x *= P["pre_limiter_gain"]
    x = Pedalboard([Limiter(threshold_db=-1.2,
                            release_ms=P["limiter_release"])])(x, sr)
    if np.abs(x).max() > 0.98:
        x *= 0.98 / np.abs(x).max()
    return x


def normalize_loudness(wav_path, mp3_path, lufs, tp, bitrate):
    out1 = run_ffmpeg(
        ["ffmpeg", "-y", "-v", "info", "-i", wav_path,
         "-af", f"loudnorm=I={lufs}:TP={tp}:LRA=11:print_format=json",
         "-f", "null", "-"])
    meas = json.loads(re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", out1, re.S).group(0))
    af = (f"loudnorm=I={lufs}:TP={tp}:LRA=11:"
          f"measured_I={meas['input_i']}:measured_TP={meas['input_tp']}:"
          f"measured_LRA={meas['input_lra']}:measured_thresh={meas['input_thresh']}:"
          f"offset={meas['target_offset']}:linear=true")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", wav_path, "-af", af,
                    "-codec:a", "libmp3lame", "-b:a", bitrate, mp3_path], check=True)


def make_ab(src, mp3_path, sr, ab_path):
    import librosa
    a, _ = librosa.load(src, sr=sr, mono=True)
    b, _ = librosa.load(mp3_path, sr=sr, mono=True)
    n = min(len(a), len(b))
    start = int(min(60, n/sr/3) * sr)
    seg = 5 * sr
    a, b = a[start:start+60*sr], b[start:start+60*sr]
    b = b * np.sqrt(np.mean(a**2)/np.mean(b**2))   # равная громкость
    ab = np.concatenate([(a if i % 2 == 0 else b)[i*seg:(i+1)*seg]
                         for i in range(12)])
    sf.write(ab_path + ".tmp.wav", ab/np.abs(ab).max()*0.95, sr, subtype="FLOAT")
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", ab_path + ".tmp.wav",
                    "-codec:a", "libmp3lame", "-b:a", "320k", ab_path], check=True)
    os.unlink(ab_path + ".tmp.wav")


def make_plot(src, mp3_path, sr, png_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import librosa

    a, _ = librosa.load(src, sr=sr, mono=True)
    b, _ = librosa.load(mp3_path, sr=sr, mono=True)

    def spectrum(y):
        S = np.abs(librosa.stft(y, n_fft=4096))
        mags = librosa.amplitude_to_db(S.mean(axis=1), ref=np.max)
        return librosa.fft_frequencies(sr=sr, n_fft=4096), mags

    def phone(y):
        sos = signal.butter(4, [250, 7000], btype="band", fs=sr, output="sos")
        return signal.sosfiltfilt(sos, y)

    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5))
    for ax, (ya, yb), title in [
        (axes[0], (a, b), "Полный тракт (hi-fi / клуб)"),
        (axes[1], (phone(a), phone(b)), "Симуляция дешёвого динамика (250 Гц – 7 кГц)"),
    ]:
        f1, m1 = spectrum(ya)
        f2, m2 = spectrum(yb)
        ax.semilogx(f1, m1, color="#888", lw=1.2, label="Оригинал")
        ax.semilogx(f2, m2, color="#e34", lw=1.4, label="Мастеринг")
        ax.set_xlim(20, 20000)
        ax.set_ylabel("дБ")
        ax.grid(alpha=.3)
        ax.legend()
        ax.set_title(title)
    axes[1].set_xlabel("Гц")
    fig.tight_layout()
    fig.savefig(png_path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------- main ----
def main():
    p = argparse.ArgumentParser(description="Мастеринг для любых устройств")
    p.add_argument("input")
    p.add_argument("-o", "--outdir", default=".")
    p.add_argument("--preset", choices=sorted(PRESETS), default="club",
                   help="club — клуб/конкурс (по умолчанию), monitor — фокус мониторов")
    p.add_argument("--lufs", type=float, default=None,
                   help="цель громкости (по умолчанию из пресета)")
    p.add_argument("--tp", type=float, default=-1.0)
    p.add_argument("--bitrate", default="320k")
    p.add_argument("--ab", action="store_true", help="A/B-файл до/после")
    p.add_argument("--plot", action="store_true", help="PNG со спектрами")
    args = p.parse_args()

    lufs = args.lufs if args.lufs is not None else PRESETS[args.preset]["lufs"]
    stem = os.path.splitext(os.path.basename(args.input))[0]
    os.makedirs(args.outdir, exist_ok=True)
    wav_out = os.path.join(args.outdir, f"{stem}_mastered.wav")
    mp3_out = os.path.join(args.outdir, f"{stem}_mastered.mp3")

    sr = probe_sr(args.input)
    print(f"Вход: {args.input} @ {sr} Гц | пресет: {args.preset} | цель: {lufs} LUFS")
    x = load_stereo(args.input, sr)
    x = master(x, sr, preset=args.preset)
    sf.write(wav_out, x, sr, subtype="PCM_24")
    print(f"WAV: {wav_out}")

    normalize_loudness(wav_out, mp3_out, lufs, args.tp, args.bitrate)
    print(f"MP3: {mp3_out}")

    for label, path in [("Оригинал", args.input), ("Мастеринг", mp3_out)]:
        I, LRA, TP = loudness(path)
        print(f"{label}: {I:.1f} LUFS | LRA {LRA:.1f} LU | TP {TP:.2f} dBTP")

    m = np.stack([x[:, 0], x[:, 1]])
    for name, sos in [
        ("саб", signal.butter(4, PRESETS[args.preset]["sub_cut"], "low", fs=sr, output="sos")),
        ("середина", signal.butter(4, [110, 6000], "band", fs=sr, output="sos")),
        ("верх >6к", signal.butter(4, 6000, "high", fs=sr, output="sos")),
    ]:
        f = signal.sosfiltfilt(sos, m, axis=1)
        print(f"Моно-корреляция {name}: {np.corrcoef(f[0], f[1])[0,1]:+.2f}")

    if args.ab:
        ab_path = os.path.join(args.outdir, f"AB_{stem}.mp3")
        make_ab(args.input, mp3_out, sr, ab_path)
        print(f"A/B: {ab_path}")
    if args.plot:
        png_path = os.path.join(args.outdir, f"{stem}_translation.png")
        make_plot(args.input, mp3_out, sr, png_path)
        print(f"График: {png_path}")


if __name__ == "__main__":
    main()
