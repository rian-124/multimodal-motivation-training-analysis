import numpy as np
import librosa
import soundfile as sf
import os


def augment_audio(file_path, output_dir, n_augment=2):
    """Augmentasi audio dengan noise, pitch shift, dan time stretch."""

    if not os.path.exists(file_path):
        return []

    y, sr = librosa.load(file_path, sr=22050)
    filename = os.path.splitext(os.path.basename(file_path))[0]

    os.makedirs(output_dir, exist_ok=True)

    augmented_files = []

    for i in range(n_augment):
        augmented = y.copy()

        # Tambah noise
        noise = np.random.normal(0, 0.005, len(augmented))
        augmented = augmented + noise

        # Pitch shift (random -2 sampai +2 semitone)
        n_steps = np.random.uniform(-2, 2)
        augmented = librosa.effects.pitch_shift(augmented, sr=sr, n_steps=n_steps)

        # Time stretch (random 0.8 sampai 1.2)
        rate = np.random.uniform(0.8, 1.2)
        augmented = librosa.effects.time_stretch(augmented, rate=rate)

        output_path = os.path.join(output_dir, f"{filename}_aug{i+1}.wav")
        sf.write(output_path, augmented, sr)
        augmented_files.append(f"{filename}_aug{i+1}.wav")

    return augmented_files
