import os
import numpy as np
import wfdb
from scipy.signal import butter, filtfilt, medfilt

FS = 360


def download_mitdb(directory="mitdb"):
    if not os.path.isdir(directory):
        os.makedirs(directory, exist_ok=True)
        print("  Descargando MIT-BIH Arrhythmia Database...")
        wfdb.dl_database("mitdb", directory)
        print("  Descarga completa")
    else:
        print(f"  Datos ya existen en {directory}")


def load_record(name, directory="mitdb"):
    record = wfdb.rdrecord(os.path.join(directory, name))
    ecg = record.p_signal.astype(np.float32)
    fs = int(record.fs)
    sig_name = record.sig_name
    units = record.units
    return ecg, fs, sig_name, units


def load_annotations(name, directory="mitdb"):
    ann = wfdb.rdann(os.path.join(directory, name), "atr")
    samples = np.array(ann.sample)
    symbols = ann.symbol
    return samples, symbols


def categorize_symbol(sym):
    if sym in ("N", ".", "L", "R", "B"):
        return "N"
    elif sym in ("V", "E"):
        return "V"
    elif sym in ("A", "a", "J", "S"):
        return "A"
    else:
        return "other"


def preprocess_ecg(signal, low=0.5, high=45, fs=FS):
    nyq = fs / 2
    b, a = butter(5, [low / nyq, high / nyq], btype="bandpass")
    filtered = filtfilt(b, a, signal)
    baseline = medfilt(filtered, kernel_size=201)
    clean = filtered - baseline
    return clean


def segment_beats(signal, r_peaks, before=120, after=180):
    beats = []
    n = len(signal)
    expected_len = before + after + 1
    for r in r_peaks:
        start_i = max(0, r - before)
        end_i = min(n, r + after + 1)
        if end_i - start_i == expected_len:
            beats.append(signal[start_i:end_i].copy())
    return beats


def normalize_beat(beat):
    m = np.mean(beat)
    s = np.std(beat)
    v_fhn = np.clip((beat - m) / (4 * s + 1e-8), -1.8, 1.8)
    return v_fhn, (m, s)


def load_and_preprocess(name, directory="mitdb"):
    ecg, fs, _, _ = load_record(name, directory=directory)
    samples, symbols = load_annotations(name, directory=directory)
    lead_ii = ecg[:, 0]
    clean = preprocess_ecg(lead_ii, fs=fs)
    normal_mask = np.array([s in ("N", ".", "L", "R", "B") for s in symbols])
    r_peaks = samples[normal_mask]
    return clean, r_peaks


def compute_mean_beat(clean_signals, r_peak_lists, fs=FS, before=120, after=180):
    all_beats = []
    for clean, r_peaks in zip(clean_signals, r_peak_lists):
        beats = segment_beats(clean, r_peaks, before=before, after=after)
        for beat in beats:
            normalized, _ = normalize_beat(beat)
            all_beats.append(normalized)
    all_beats = np.array(all_beats)
    mean_beat = np.mean(all_beats, axis=0)
    return mean_beat
