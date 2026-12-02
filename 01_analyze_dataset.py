#!/usr/bin/env python3
"""Audyt zbioru WAV: metadane, liczebność klas, długości i poziomy nagrań."""
import csv
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from audio_augmentation import read_audio
from recording_levels import measure_levels, plot_levels

DATASET = Path("dataset")
OUTPUT = Path("reports/stage1")
CLASSES = ["cold", "hot", "unknown"]
FIELDS = ["path", "class", "status", "error", "sample_rate", "channels", "duration_s",
          "peak_dbfs", "rms_dbfs", "crest_factor_db", "dc_offset_max", "clipped_fraction", "quiet_fraction"]


def class_of(rel):
    """Klasa wynika z nazwy folderu (cool = cold)."""
    folders = {p.lower() for p in rel.parts[:-1]}
    if folders & {"cold", "cool"}:
        return "cold"
    return "hot" if "hot" in folders else "unknown"


def analyze(path):
    rel = path.relative_to(DATASET)
    row = dict.fromkeys(FIELDS, "")
    row.update(path=rel.as_posix(), **{"class": class_of(rel)})
    try:
        sr, audio = read_audio(path)
        audio = audio.reshape(len(audio), -1)
        row.update(status="ok", sample_rate=sr, channels=audio.shape[1],
                   duration_s=len(audio) / sr, **measure_levels(audio, sr))
    except Exception as exc:
        row.update(status="corrupt", error=f"{type(exc).__name__}: {exc}")
    return row


def plot_class_counts(rows, path):
    counts = Counter(r["class"] for r in rows)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(CLASSES, [counts[c] for c in CLASSES], color=["steelblue", "tomato", "gray"])
    ax.set(xlabel="Klasa", ylabel="Liczba plików WAV", title="Liczebność klas")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_durations(rows, path):
    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.histogram_bin_edges([r["duration_s"] for r in rows], bins="auto")
    for label in CLASSES:
        durations = [r["duration_s"] for r in rows if r["class"] == label]
        if durations:
            ax.hist(durations, bins=bins, alpha=.6, label=label)
    ax.set(xlabel="Długość [s]", ylabel="Liczba nagrań", title="Długości nagrań")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    rows = [analyze(p) for p in sorted(DATASET.rglob("*.wav"))]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with (OUTPUT / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    valid = [r for r in rows if r["status"] == "ok"]
    plot_class_counts(rows, OUTPUT / "class_counts.png")
    plot_durations(valid, OUTPUT / "duration_histogram.png")
    plot_levels(valid, OUTPUT / "recording_levels.png")
    print(f"Przeanalizowano {len(rows)} plików WAV ({len(rows) - len(valid)} uszkodzonych). Wyniki: {OUTPUT}")


if __name__ == "__main__":
    main()
