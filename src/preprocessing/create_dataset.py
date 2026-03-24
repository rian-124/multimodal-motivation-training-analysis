import os
import pandas as pd
from src.exceptions.not_found_error import NotFoundError


def create_dataset_from_excel(excel_path, output_csv):

    if not os.path.exists(excel_path):
        raise NotFoundError(f"File tidak ditemukan: {excel_path}")

    df = pd.read_excel(excel_path)

    dataset = pd.DataFrame()

    dataset["text"] = df["Silakan ceritakan pengalaman belajar hari ini dengan 2–4 kalimat.\nJelaskan bagaimana perasaan Anda, tingkat fokus, dan pendapat Anda terhadap materi atau metode dosen.  "]

    dataset["audio"] = df['Upload rekaman suara 20–40 detik atau 1 sampai 4 kalimat tentang pengalaman belajar hari ini\nCeritakan secara singkat:\n- Perasaan Anda selama mengikuti perkuliahan\n- Tingkat motivasi belajar Anda hari ini\n- Pendapat Anda terhadap materi yang di sampaikan        oleh dosen.\nContoh isi rekaman suara:\n"Hari ini saya mengikuti perkuliahan dengan cukup fokus dan merasa cukup termotivasi untuk belajar. Materi yang disampaikan dosen cukup jelas dan mudah dipahami karena diberikan beberapa contoh. Secara keseluruhan, pembelajaran hari ini cukup menarik dan membuat saya lebih semangat untuk belajar."']

    dataset["keaktifan"] = df["Bagaimana tingkat keaktifan kamu selama perkuliahan ini?"] \
        .str.extract(r'(\d)').astype(int)

    dataset["motivasi"] = df["Bagaimana tingkat motivasi belajar kamu hari ini?"] \
        .str.extract(r'(\d)').astype(int)

    dataset = dataset[["text", "audio", "keaktifan", "motivasi"]]

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    dataset.to_csv(output_csv, index=False)

    print("Dataset berhasil dibuat:", output_csv)