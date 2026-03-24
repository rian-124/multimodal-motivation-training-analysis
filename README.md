# Multimodal Motivation Training

Sistem analisis motivasi belajar mahasiswa menggunakan pendekatan multimodal (teks + audio) dengan algoritma Gaussian Naive Bayes.

## Deskripsi

Project ini merupakan bagian dari skripsi yang bertujuan untuk menganalisis tingkat motivasi belajar mahasiswa berdasarkan dua modalitas input:
- **Teks** — cerita pengalaman belajar mahasiswa
- **Audio** — rekaman suara mahasiswa

Model mengklasifikasikan motivasi ke dalam 5 skala:
| Skala | Label |
|-------|-------|
| 1 | Sangat Tidak Termotivasi |
| 2 | Tidak Termotivasi |
| 3 | Cukup Termotivasi |
| 4 | Termotivasi |
| 5 | Sangat Termotivasi |

## Arsitektur

```
Input Teks ──► Text Cleaning (Sastrawi) ──► TF-IDF (100 fitur) ──┐
                                                                   ├──► Feature Fusion ──► Gaussian Naive Bayes ──► Prediksi (Skala 1-5)
Input Audio ──► Konversi WAV ──► Ekstraksi Fitur (37 fitur) ──────┘
```

### Feature Extraction

**Teks (100 fitur):**
- TF-IDF Vectorizer dengan stopword removal bahasa Indonesia (Sastrawi)

**Audio (37 fitur):**
- MFCC mean (13) — karakteristik suara
- MFCC std (13) — variasi intonasi
- RMS Energy (1) — volume/semangat
- Zero Crossing Rate (1) — kecepatan bicara
- Pitch mean & std (2) — intonasi
- Spectral Contrast (7) — variasi nada

## Struktur Project

```
├── app.py                    # Pipeline utama (preprocessing → augmentasi → training)
├── predict.py                # Prediksi input baru
├── compare_models.py         # Perbandingan model (teks vs audio vs multimodal)
├── test_predict.py           # Testing prediksi 5 skala
├── src/
│   ├── preprocessing/
│   │   ├── create_dataset.py       # Konversi Excel → CSV
│   │   ├── convert_audio_wav.py    # Konversi audio → WAV
│   │   ├── preprocess_text.py      # Text cleaning & stopword removal
│   │   ├── extract_audio.py        # Ekstraksi fitur audio (MFCC, RMS, Pitch, dll)
│   │   ├── augment_text.py         # Augmentasi teks (sinonim)
│   │   └── augment_audio.py        # Augmentasi audio (noise, pitch shift, time stretch)
│   ├── services/
│   │   ├── train_model.py          # Pipeline training model
│   │   ├── model_service.py        # Pembuatan model (GaussianNB + Kalibrasi)
│   │   ├── feature_extraction.py   # Ekstraksi & fusi fitur teks + audio
│   │   ├── evaluation_service.py   # Evaluasi model & confusion matrix
│   │   └── augment_service.py      # Augmentasi data untuk balancing kelas
│   ├── dataset/
│   │   ├── rawData/                # Data mentah (Excel)
│   │   └── processed/             # Data hasil preprocessing (CSV)
│   ├── models/                    # Model hasil training (.pkl)
│   ├── exceptions/                # Custom exception classes
│   └── utils/                     # Constants & utilities
```

## Instalasi

```bash
pip install pandas numpy scikit-learn librosa pydub soundfile sastrawi joblib matplotlib openpyxl
```

## Penggunaan

### Training Model
```bash
python app.py
```

### Prediksi Input Baru
```bash
python predict.py
```

### Perbandingan Model
```bash
python compare_models.py
```

## Hasil Evaluasi

| Model | Accuracy | F1 Macro | F1 Weighted |
|-------|----------|----------|-------------|
| Teks Saja | 78.26% | 76.04% | 77.44% |
| Audio Saja | 82.61% | 83.67% | 82.39% |
| **Multimodal (Teks + Audio)** | **82.61%** | **80.00%** | **82.61%** |

## Teknologi

- Python 3
- Scikit-learn (Gaussian Naive Bayes, CalibratedClassifierCV)
- Librosa (audio feature extraction)
- Sastrawi (Indonesian NLP)
- TF-IDF (text feature extraction)
