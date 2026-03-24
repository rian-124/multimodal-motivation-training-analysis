import os
from src.preprocessing.create_dataset import create_dataset_from_excel
from src.preprocessing.convert_audio_wav import convert_audio_to_wav
from src.services.augment_service import augment_dataset
from src.services.train_model import train_model_pipeline

from src.utils.constants import (
    DATASET_EXCEL_PATH,
    DATASET_CSV_PATH,
    DATASET_AUGMENTED_PATH,
    AUDIO_INPUT_PATH,
    AUDIO_OUTPUT_PATH
)


def is_newer(source, target):
    """Cek apakah source lebih baru dari target, atau target belum ada."""
    if not os.path.exists(target):
        return True
    return os.path.getmtime(source) > os.path.getmtime(target)


def main():

    print("=== PIPELINE ANALISIS MOTIVASI BELAJAR ===")

    if is_newer(DATASET_EXCEL_PATH, DATASET_CSV_PATH):
        print("Data baru terdeteksi, membuat dataset CSV...")
        create_dataset_from_excel(
            DATASET_EXCEL_PATH,
            DATASET_CSV_PATH
        )
    else:
        print(f"Dataset CSV sudah up-to-date, skip pembuatan dataset.")

    if is_newer(DATASET_EXCEL_PATH, AUDIO_OUTPUT_PATH):
        print("Data baru terdeteksi, mengkonversi audio ke WAV...")
        convert_audio_to_wav(
            AUDIO_INPUT_PATH,
            AUDIO_OUTPUT_PATH
        )
    else:
        print(f"Audio WAV sudah up-to-date, skip konversi audio.")

    if is_newer(DATASET_CSV_PATH, DATASET_AUGMENTED_PATH):
        print("Melakukan augmentasi data...")
        augment_dataset(DATASET_CSV_PATH, DATASET_AUGMENTED_PATH)
    else:
        print(f"Data augmented sudah up-to-date, skip augmentasi.")

    train_model_pipeline(DATASET_AUGMENTED_PATH)

    print("\nPipeline selesai")


if __name__ == "__main__":
    main()