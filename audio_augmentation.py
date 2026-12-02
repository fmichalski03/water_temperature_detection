import numpy as np
from scipy.io import wavfile

MAX_PEAK = .999
GAIN_RANGE_DB = (-3, 3)
SNR_RANGE_DB = (25, 40)


def read_audio(path):
    sr, raw = wavfile.read(path)
    if raw.dtype.kind == "u":
        mid = (np.iinfo(raw.dtype).max + 1) / 2
        audio = (raw.astype(np.float64) - mid) / mid
    elif raw.dtype.kind == "i":
        audio = raw.astype(np.float64) / (np.iinfo(raw.dtype).max + 1)
    else:
        audio = raw.astype(np.float64)
    return sr, audio


def rms(x):
    return np.sqrt(np.mean(x ** 2))


def add_gain(audio, gain_db):
    return audio * 10 ** (gain_db / 20)


def add_noise(audio, snr_db, rng):
    noise = rng.normal(size=audio.shape)
    noise *= rms(audio) / 10 ** (snr_db / 20) / rms(noise)
    return audio + noise


def augment(audio, rng, mode):
    y = audio.copy()
    params = dict(mode=mode, gain_db="", snr_db="")
    if mode in ("gain", "both"):
        params["gain_db"] = rng.uniform(*GAIN_RANGE_DB)
        y = add_gain(y, params["gain_db"])
    if mode in ("noise", "both"):
        params["snr_db"] = rng.uniform(*SNR_RANGE_DB)
        y = add_noise(y, params["snr_db"], rng)
    peak = np.abs(y).max()
    if peak > MAX_PEAK:
        y *= MAX_PEAK / peak
    return y.astype(np.float32), params
