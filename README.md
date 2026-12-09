# 🎛️ Audio Mastering Skill

[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![FFmpeg](https://img.shields.io/badge/ffmpeg-required-orange.svg)](https://ffmpeg.org/)

Мастеринг музыки с фокусом на **трансляцию** — трек одинаково убедительно звучит
и на hi-fi / клубной системе, и на динамике телефона. Оформлено как переносимый
скилл (SKILL.md + скрипты), который можно подключить к **любой нейронке** или
использовать как обычный CLI-инструмент.

## Установка из GitHub

```bash
git clone https://github.com/capsolo/audio-mastering.git
cd audio-mastering
pip install numpy scipy soundfile librosa pedalboard matplotlib static-ffmpeg
```

Или скачайте [ZIP-архив](https://github.com/capsolo/audio-mastering/archive/refs/heads/main.zip)
и распакуйте — установка через git не обязательна.

Готовый скилл одним файлом: **[audio-mastering.skill](https://github.com/capsolo/audio-mastering/releases/latest/download/audio-mastering.skill)**
на странице [Releases](https://github.com/capsolo/audio-mastering/releases) — загрузите
его в агента, поддерживающего формат `.skill`, и мастеринг будет доступен из коробки.

## Возможности

- **Анализ трека**: темп, тональность, энергия по полосам, динамика (crest),
  гармоника/перкуссия, громкость (LUFS / LRA / True Peak).
- **Мастеринг одной командой**: моно-саб, психоакустические гармоники баса,
  многополосный контроль низа, EQ, клеящая компрессия, реверб-сэнд,
  стерео-ширина на верхах, сатурация, лимитер, нормализация громкости.
- **Автоматическая верификация**: LUFS / True Peak до и после,
  моно-корреляция по полосам.
- **A/B-файл** для слепого сравнения на равной громкости.
- **График трансляции**: спектры до/после на полном тракте и через симуляцию
  дешёвого динамика.

## Быстрый старт

```bash
pip install numpy scipy soundfile librosa pedalboard matplotlib static-ffmpeg

# Анализ
python scripts/analyze_track.py track.wav

# Мастеринг: WAV 24-бит + MP3 320 kbps + A/B + график
python scripts/master_audio.py track.wav -o out/ --ab --plot
```

`static-ffmpeg` автоматически скачивает ffmpeg/ffprobe. Если ffmpeg уже
установлен в системе — пакет не нужен.

## Результат

| Файл | Что это |
|---|---|
| `out/track_mastered.wav` | мастер, 24 бит, исходная частота дискретизации |
| `out/track_mastered.mp3` | мастер, 320 kbps |
| `out/AB_track.mp3` | 5 с оригинал / 5 с мастер попеременно, **на равной громкости** |
| `out/track_translation.png` | спектры до/после: полный тракт и «телефон» |

Плюс измерения в консоли:

```
Оригинал:  -15.7 LUFS | LRA 1.7 LU | TP -4.10 dBTP
Мастеринг:  -9.4 LUFS | LRA 1.5 LU | TP -0.60 dBTP
Моно-корреляция саб <110: +1.00
Моно-корреляция середина: +0.90
Моно-корреляция верх >6к: +0.78
```

## Примеры

### Клубный мастеринг из MP3

```bash
python scripts/master_audio.py capsolo-improve.mp3 -o out/ --ab --plot
# → -13.7 LUFS / TP +0.30 dBTP (клиппинг!)
# →  -9.5 LUFS / TP -0.50 dBTP ✅
```

### Трек для стримингов (Spotify, Яндекс.Музыка)

```bash
python scripts/master_audio.py track.wav -o out/ --lufs -14
```

### Только WAV для конкурса, без лишних файлов

```bash
python scripts/master_audio.py capsolo-polirol.wav -o release/
# → -12.5 LUFS / TP +0.20 dBTP
# →  -9.4 LUFS / TP -0.50 dBTP, WAV 24 бит / 44.1 кГц + MP3 320
```

### Реальные результаты

Четыре трека, обработанные этой цепочкой (измерения ffmpeg ebur128):

| Трек | Характер | Было | Стало | Бас на «телефоне» |
|---|---|---|---|---|
| Melodic midtempo, 112 BPM | мягкий, минорный | −13.7 LUFS, TP +0.30 | −9.5 LUFS, TP −0.50 | +3.3 дБ |
| Phonk/wave, 148 BPM | 81% энергии ниже 250 Гц | −15.9 LUFS, TP −3.80 | −9.5 LUFS, TP −0.10 | +6.0 дБ |
| Электроника, 170 BPM | плотный, перкуссионный | −15.7 LUFS, TP −4.10 | −9.4 LUFS, TP −0.60 | +5.5 дБ |
| Басовый, 152 BPM, G minor | 71% энергии ниже 250 Гц | −12.5 LUFS, TP +0.20 | −9.4 LUFS, TP −0.50 | +1.6 дБ |

Моно-корреляция саба во всех случаях +1.00 — низ не разваливается в моно.

## Настройка

```bash
python scripts/master_audio.py track.wav -o out/ \
    --preset monitor \  # club (по умолчанию) или monitor (фокус мониторов)
    --lufs -14 \        # цель громкости: -9.5 клуб/конкурс, -14 стриминги
    --tp -1.0 \         # потолок True Peak
    --bitrate 320k      # битрейт MP3
```

**Пресеты:** `club` — громкий клубный/конкурсный мастер (−9.5 LUFS);
`monitor` — стабильный фантомный центр, бережная компрессия, −12 LUFS
для прослушивания в фокусе качественных мониторов.

## Почему это работает на любых устройствах

1. **Моно-саб < 110 Гц** — клубные сабвуферы и телефоны играют низ в моно;
   бас не разваливается и не «фазит».
2. **Психоакустические гармоники баса** — обертоны 90–400 Гц позволяют мозгу
   «достроить» низ там, где динамик физически не может его сыграть.
3. **Анти-резкость на 7 кГц + воздух на 11 кГц** — дешёвые твитеры не царапают,
   а хорошие системы получают «воздух».
4. **Реверб только в середине (300–5000 Гц)** — пространство без размытия низа.
5. **Ширина стерео только на верхах** — объём в наушниках, безопасная моно-сумма.

Подробно о каждой ступени и её настройке под жанр —
в [references/chain.md](references/chain.md).

## Использование со скиллами ИИ

Скилл соответствует формату `SKILL.md` (YAML frontmatter + инструкции).
Загрузите папку в агента, поддерживающего скиллы, или просто дайте нейронке
прочитать `SKILL.md` — в нём описаны установка, рабочий процесс,
контрольные метрики и типичные ошибки (Windows-кодировки, оси фильтров).

## Структура

```
audio-mastering/
├── SKILL.md                    # инструкция для ИИ-агентов
├── scripts/
│   ├── analyze_track.py        # анализ трека
│   └── master_audio.py         # мастеринг + верификация
└── references/
    └── chain.md                # справочник по цепочке обработки
```

## Зависимости

Python 3.10+, `numpy`, `scipy`, `soundfile`, `librosa`, `pedalboard`,
`matplotlib`, ffmpeg (системный или через `static-ffmpeg`).

## Лицензия

MIT — используйте свободно, в том числе в своих проектах и скиллах.
