#!/usr/bin/env python3
"""Podział zbioru na train/validation/test (80/10/10) z kopiowaniem plików.

Identyczne nagrania (ten sam hash audio) trafiają zawsze do tego samego podziału,
a proporcje klasa/typ nagrywającego są zachowane w każdym podziale.
"""
import hashlib
from pathlib import Path
import re
import shutil
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from audio_augmentation import read_audio

INPUT = Path("dataset")
OUTPUT = Path("data")
SEED = 42


def person_type(name):
    """Rodzina nazwy pliku (kto / jak nagrywał)."""
    name = name.lower()
    if name.startswith("kacper_"):
        return "Kacper"
    if name.startswith("radek-"):
        return "Radek"
    if name.isdigit():
        return "numeric"
    if re.fullmatch(r"(zimna|ciepla)\d+", name):
        return "polish_label"
    return "hot_dash"


def scan():
    records = []
    for path in sorted(INPUT.rglob("*.wav")):
        folders = {p.lower() for p in path.relative_to(INPUT).parts[:-1]}
        label = "cold" if folders & {"cold", "cool"} else "hot"
        sr, audio = read_audio(path)
        digest = hashlib.sha256(np.ascontiguousarray(audio).tobytes() + str(sr).encode()).hexdigest()
        records.append(dict(path=path, label=label, group=digest,
                            stratum=label + "/" + person_type(path.stem)))
    return records


def main():
    records = scan()
    strata = [r["stratum"] for r in records]
    groups = [r["group"] for r in records]
    cv = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    folds = [test for _, test in cv.split(np.zeros(len(records)), strata, groups)]
    splits = {"test": folds[0], "validation": folds[1], "train": np.concatenate(folds[2:])}

    for subset, indices in splits.items():
        for i in indices:
            r = records[i]
            target = OUTPUT / subset / r["label"] / r["path"].name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(r["path"], target)
        print(subset, len(indices))


if __name__ == "__main__":
    main()
