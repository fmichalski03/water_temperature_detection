"""Reprezentacje audio (STFT, log-Mel, MFCC i cechy dla MLP) wspólne dla MLP i CNN."""
from math import gcd
import librosa
import numpy as np
from scipy.signal import resample_poly

SR = 16000          # docelowa częstotliwość próbkowania
LENGTH = SR         # każde nagranie ma dokładnie 1 s
N_FFT, HOP = 512, 256
N_MELS, N_MFCC = 32, 13
FLOOR = 1e-12       # dolna granica mocy przed logarytmem

FREQS = np.fft.rfftfreq(N_FFT, 1 / SR)
MEL_FILTERS = librosa.filters.mel(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=0, fmax=SR / 2, htk=True, norm=1)

SPECTRAL = ["centroid_hz", "bandwidth_hz", "rolloff85_hz", "flatness", "flux", "zcr", "rms", "low_ratio", "high_ratio"]
FEATURE_NAMES = ([f"mfcc_{i:02d}_{stat}" for stat in ("mean", "std") for i in range(N_MFCC)] +
                 [f"{name}_{stat}" for name in SPECTRAL for stat in ("mean", "std")])


def prepare(audio, sr):
    """Mono, 16 kHz, przycięte lub dopełnione zerami do 1 s."""
    x = audio.mean(axis=1) if audio.ndim == 2 else audio
    if sr != SR:
        g = gcd(int(sr), SR)
        x = resample_poly(x, SR // g, int(sr) // g)
    return np.pad(x[:LENGTH], (0, max(0, LENGTH - len(x))))


def to_db(power):
    return 10 * np.log10(np.maximum(power, FLOOR))


def extract(audio, sr):
    x = prepare(audio, sr)

    # Widma
    spectrum = librosa.stft(x, n_fft=N_FFT, hop_length=HOP, window="hann") / np.hanning(N_FFT + 1)[:-1].sum()
    power = np.abs(spectrum) ** 2
    log_power = to_db(power)
    log_mel = to_db(MEL_FILTERS @ power)
    mfcc = librosa.feature.mfcc(S=log_mel, n_mfcc=N_MFCC)

    # Cechy widmowe (każda: jedna wartość na ramkę STFT)
    mass = power.sum(axis=0)
    weights = np.divide(power, mass, out=np.zeros_like(power), where=mass > 0)  # rozkład mocy po częstotliwościach
    f = FREQS[:, None]
    centroid = (f * weights).sum(axis=0)
    bandwidth = np.sqrt((((f - centroid) ** 2) * weights).sum(axis=0))
    rolloff = FREQS[np.argmax(np.cumsum(weights, axis=0) >= .85, axis=0)]
    flatness = np.exp(np.log(np.maximum(power, FLOOR)).mean(axis=0)) / np.maximum(power.mean(axis=0), FLOOR)
    flatness[mass == 0] = 0
    flux = np.r_[0, np.sqrt((np.diff(weights, axis=1) ** 2).sum(axis=0))]
    low = weights[FREQS < 1000].sum(axis=0)
    high = weights[FREQS >= 4000].sum(axis=0)

    # Cechy czasowe na tych samych ramkach
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, (N_FFT // 2, N_FFT // 2)), N_FFT)[::HOP]
    zcr = np.mean(np.diff(np.signbit(frames), axis=1), axis=1)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))

    features = list(mfcc.mean(axis=1)) + list(mfcc.std(axis=1))
    for values in [centroid, bandwidth, rolloff, flatness, flux, zcr, rms, low, high]:
        features += [values.mean(), values.std()]

    return dict(waveform=x.astype(np.float32), log_power=log_power.astype(np.float32),
                log_mel=log_mel.astype(np.float32), mfcc=mfcc.astype(np.float32),
                features=np.array(features, dtype=np.float32))
