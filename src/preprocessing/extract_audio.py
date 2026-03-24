import os
import librosa
import numpy as np
from src.exceptions.not_found_error import NotFoundError


def extract_mfcc(file_path):

    if not os.path.exists(file_path):
        raise NotFoundError(f"File audio tidak ditemukan: {file_path}")

    try:

        y, sr = librosa.load(file_path, sr=22050)

        mfcc = librosa.feature.mfcc(
            y=y,
            sr=sr,
            n_mfcc=13
        )

        mfcc_mean = np.mean(mfcc.T, axis=0)

        return mfcc_mean

    except Exception as e:

        print(f"Gagal memproses audio: {file_path}")
        print(e)
        return None


def extract_audio_features_full(file_path):
    """Ekstrak fitur audio lengkap: MFCC mean+std, RMS, ZCR, Pitch, Spectral Contrast."""

    if not os.path.exists(file_path):
        raise NotFoundError(f"File audio tidak ditemukan: {file_path}")

    try:
        y, sr = librosa.load(file_path, sr=22050)

        features = []

        # MFCC mean (13 fitur)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        features.extend(np.mean(mfcc.T, axis=0))

        # MFCC std (13 fitur) - variasi intonasi
        features.extend(np.std(mfcc.T, axis=0))

        # RMS Energy (1 fitur) - volume/semangat
        rms = librosa.feature.rms(y=y)
        features.append(np.mean(rms))

        # Zero Crossing Rate (1 fitur) - kecepatan bicara
        zcr = librosa.feature.zero_crossing_rate(y)
        features.append(np.mean(zcr))

        # Pitch/F0 mean & std (2 fitur) - intonasi
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        pitch_values = pitches[magnitudes > np.median(magnitudes)]
        pitch_values = pitch_values[pitch_values > 0]
        if len(pitch_values) > 0:
            features.append(np.mean(pitch_values))
            features.append(np.std(pitch_values))
        else:
            features.extend([0.0, 0.0])

        # Spectral Contrast (7 fitur) - variasi nada
        contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
        features.extend(np.mean(contrast.T, axis=0))

        return np.array(features)

    except Exception as e:
        print(f"Gagal memproses audio: {file_path}")
        print(e)
        return None


# Total fitur: 13 + 13 + 1 + 1 + 2 + 7 = 37 fitur
AUDIO_FEATURES_SIZE = 37