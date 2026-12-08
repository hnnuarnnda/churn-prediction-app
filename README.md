# Aplikasi Prediksi Customer Churn

Tugas Besar Machine Learning (Part 3)
Nama : Hannu Dwi Arnanda
NPM  : 202343501443

Aplikasi web untuk memprediksi apakah pelanggan telekomunikasi akan berhenti berlangganan (churn).
Model: Neural Network (PyTorch) hasil training di Google Colab, disimpan sebagai `model_churn.pth`.

## Fitur
- User Interface (Vue.js): form data pelanggan dan hasil prediksi (probabilitas, tingkat risiko).
- REST API (FastAPI): `POST /predict`, `GET /health`, dokumentasi otomatis di `/docs`.
- Model `.pth` sudah termasuk di dalam repositori ini.

## Struktur
```
app/main.py            API FastAPI dan penyaji halaman web
app/model.py           Memuat model_churn.pth dan preprocessing
static/index.html      Tampilan web (Vue.js)
static/vue.global.prod.js   Library Vue (disimpan lokal, tanpa internet)
model_churn.pth        Model PyTorch hasil training
notebooks/             Notebook Google Colab (Part 2)
tests/                 Pengujian otomatis
```

## Cara menjalankan
```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```
Buka http://127.0.0.1:8000 di browser.

Pengujian: `python -m pytest -q tests`

## Performa model (data test, threshold 0,45)
Accuracy 0,735 | Precision 0,500 | Recall 0,829 | F1 0,624 | ROC-AUC 0,843
