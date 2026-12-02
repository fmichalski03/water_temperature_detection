#!/usr/bin/env python3
"""Augmentacja zbioru treningowego (gain, szum, gain+szum). Oryginały zostają bez zmian."""
import argparse
import csv
from pathlib import Path
import numpy as np
from scipy.io import wavfile
from audio_augmentation import read_audio, augment

MODES = ["gain", "noise", "both"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/train"))
    parser.add_argument("--output", type=Path, default=Path("data/train_augmented"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    records = []
    for path in sorted(args.input.rglob("*.wav")):
        rel = path.relative_to(args.input)
        sr, audio = read_audio(path)
        for mode in MODES:
            out = rel.with_name(f"{rel.name}__{mode}.wav")
            y, params = augment(audio, rng, mode)
            (args.output / out).parent.mkdir(parents=True, exist_ok=True)
            wavfile.write(args.output / out, sr, y)
            records.append(dict(source=rel.as_posix(), output=out.as_posix(), status="ok", **params))

    with (args.output / "augmentation_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(f"Wygenerowano {len(records)} plików w {args.output}")


if __name__ == "__main__":
    main()
