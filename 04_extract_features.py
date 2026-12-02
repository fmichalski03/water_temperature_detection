#!/usr/bin/env python3
"""Ekstrakcja cech (STFT, log-Mel, MFCC, cechy MLP) ze zbiorów train/validation/test.

Do treningu dodawane są pliki z data/train_augmented (jeśli istnieją).
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from audio_augmentation import read_audio
from audio_features import extract, FEATURE_NAMES, SR

DATA = Path("data")
OUTPUT = Path("features")
SUBSETS = ["train", "validation", "test"]


def list_files(subset):
    """Zwraca (ścieżka wav, ścieżka względna wyjścia, etykieta)."""
    sources = [(DATA / subset, Path(subset))]
    if subset == "train":
        sources.append((DATA / "train_augmented", Path("train/augmented")))
    files = []
    for root, prefix in sources:
        for wav in sorted(root.rglob("*.wav")):
            rel = wav.relative_to(root)
            files.append((wav, (prefix / rel).with_suffix(".npz"), rel.parts[0]))  # folder = klasa
    return files


def plot_examples(examples, path):
    """Przebieg i reprezentacje dla jednego nagrania z każdej klasy."""
    fig, axes = plt.subplots(4, 2, figsize=(12, 12))
    for col, (label, result) in enumerate(examples):
        axes[0, col].plot(np.arange(len(result["waveform"])) / SR, result["waveform"], lw=.5)
        axes[0, col].set(title=label, xlabel="Czas [s]", ylabel="Amplituda")
        for row, key, title in [(1, "log_power", "Spektrogram STFT [dB]"), (2, "log_mel", "Log-Mel [dB]"), (3, "mfcc", "MFCC")]:
            values = result[key]
            limits = dict(vmin=-120, vmax=0) if key != "mfcc" else {}
            im = axes[row, col].imshow(values, origin="lower", aspect="auto", extent=[0, 1, 0, values.shape[0]], **limits)
            axes[row, col].set(title=title, xlabel="Czas [s]")
            fig.colorbar(im, ax=axes[row, col], fraction=.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    OUTPUT.mkdir(exist_ok=True)
    examples = {}  # po jednym nagraniu z klasy (treningowym), do wykresu
    for subset in SUBSETS:
        features, labels, paths = [], [], []
        for wav, out, label in list_files(subset):
            sr, audio = read_audio(wav)
            result = extract(audio, sr)
            (OUTPUT / out).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(OUTPUT / out, **result)
            features.append(result["features"])
            labels.append(int(label == "hot"))
            paths.append(out.as_posix())
            if subset == "train":
                examples.setdefault(label, result)
        np.savez_compressed(OUTPUT / f"{subset}_mlp.npz", X=np.array(features), y=np.array(labels),
                            paths=np.array(paths), feature_names=np.array(FEATURE_NAMES))
        print(subset, len(paths))

    # Standaryzacja cech dopasowana wyłącznie na zbiorze treningowym.
    with np.load(OUTPUT / "train_mlp.npz") as train:
        mean, std = train["X"].mean(axis=0), train["X"].std(axis=0)
    np.savez(OUTPUT / "mlp_scaler_train.npz", mean=mean, scale=np.where(std < 1e-8, 1, std))
    plot_examples([(label, examples[label]) for label in ("cold", "hot")], OUTPUT / "representations.png")


if __name__ == "__main__":
    main()
