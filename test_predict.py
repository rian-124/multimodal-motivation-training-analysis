from predict import predict_motivasi
import joblib

MODEL_PATH = "src/models/model.pkl"

LABEL_MOTIVASI = {
    1: "Sangat Tidak Termotivasi",
    2: "Tidak Termotivasi",
    3: "Cukup Termotivasi",
    4: "Termotivasi",
    5: "Sangat Termotivasi"
}

# Data dummy untuk test tiap skala
test_data = [
    {
        "skala_harapan": 1,
        "text": "Ngantuk banget sumpah hari ini belajar nya, mumet tugasnya nggak ngerti. Saya tidak semangat sama sekali dan ingin cepat pulang",
        "audio": "src/dataset/audio_wav/audio14.wav"
    },
    {
        "skala_harapan": 2,
        "text": "Hari ini saya mengikuti perkuliahan dengan motivasi yang tidak terlalu tinggi, materi yang dibahas terasa cukup padat dan kurang menarik",
        "audio": "src/dataset/audio_wav/audio12.wav"
    },
    {
        "skala_harapan": 3,
        "text": "saya mengikuti perkuliahan offline dengan perasaan cukup baik. Motivasi belajar saya hari ini juga cukup, materi yang disampaikan cukup jelas",
        "audio": "src/dataset/audio_wav/audio19.wav"
    },
    {
        "skala_harapan": 4,
        "text": "Saya merasa cukup termotivasi saat belajar hari ini, materi yang disampaikan dosen jelas dan mudah dipahami sehingga saya cukup fokus",
        "audio": "src/dataset/audio_wav/audio1.wav"
    },
    {
        "skala_harapan": 5,
        "text": "Saya sangat senang dan termotivasi hari ini, dosen menjelaskan dengan sangat jelas menggunakan contoh yang mudah dipahami. Sangat menarik dan seru",
        "audio": "src/dataset/audio_wav/audio2.wav"
    },
]

model = joblib.load(MODEL_PATH)
classes = model.classes_

print("=" * 60)
print("TEST PREDIKSI MOTIVASI - 5 SKALA")
print("=" * 60)

for data in test_data:
    pred, prob = predict_motivasi(data["text"], data["audio"])

    print(f"\n--- Skala Harapan: {data['skala_harapan']} ---")
    print(f"Teks: {data['text'][:80]}...")

    for skala, p in zip(classes, prob):
        label = LABEL_MOTIVASI.get(skala, f"Skala {skala}")
        bar = "█" * int(p * 30)
        print(f"  {label} ({skala}): {round(p * 100, 2):>6}%  {bar}")

    pred_label = LABEL_MOTIVASI.get(pred, pred)
    match = "✓" if pred == data["skala_harapan"] else "✗"
    print(f"  Prediksi: {pred_label} ({pred}) {match}")

print(f"\n{'=' * 60}")