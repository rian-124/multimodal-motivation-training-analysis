import os
import pandas as pd
from collections import Counter

from src.preprocessing.augment_text import augment_text
from src.preprocessing.augment_audio import augment_audio

from src.utils.constants import AUDIO_OUTPUT_PATH


def augment_dataset(dataset_path, output_path, target_column="motivasi"):
    """Augmentasi data untuk menyeimbangkan kelas yang sedikit."""

    data = pd.read_csv(dataset_path)

    counter = Counter(data[target_column])
    max_count = max(counter.values())

    print(f"\nDistribusi {target_column} sebelum augmentasi:")
    for skala in sorted(counter):
        print(f"  Skala {skala}: {counter[skala]} data")

    new_rows = []

    for skala in sorted(counter):
        subset = data[data[target_column] == skala]
        n_needed = max_count - counter[skala]

        if n_needed == 0:
            continue

        print(f"\nAugmentasi skala {skala}: perlu tambah {n_needed} data")

        augmented_count = 0

        while augmented_count < n_needed:
            for _, row in subset.iterrows():
                if augmented_count >= n_needed:
                    break

                # Augmentasi teks
                aug_texts = augment_text(row["text"], n_augment=1)

                # Augmentasi audio
                audio_path = os.path.join(AUDIO_OUTPUT_PATH, row["audio"])
                aug_audios = augment_audio(audio_path, AUDIO_OUTPUT_PATH, n_augment=1)

                if aug_texts and aug_audios:
                    new_row = {
                        "text": aug_texts[0],
                        "audio": aug_audios[0],
                        "keaktifan": row["keaktifan"],
                        "motivasi": row["motivasi"]
                    }
                    new_rows.append(new_row)
                    augmented_count += 1

    augmented_data = pd.concat([data, pd.DataFrame(new_rows)], ignore_index=True)

    augmented_data.to_csv(output_path, index=False)

    new_counter = Counter(augmented_data[target_column])
    print(f"\nDistribusi {target_column} setelah augmentasi:")
    for skala in sorted(new_counter):
        print(f"  Skala {skala}: {new_counter[skala]} data")

    print(f"\nTotal data: {len(data)} -> {len(augmented_data)}")

    return output_path