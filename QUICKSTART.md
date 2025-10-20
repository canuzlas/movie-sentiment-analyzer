# 🎬 Movie Sentiment Analyzer - Quick Start

## ✅ Project Setup Complete!

Tebrikler! Proje dosyaları başarıyla oluşturuldu.

## 📂 Proje Yapısı

```
movie-sentiment-analyzer/
├── .gitignore                      # Git ignore kuralları
├── README.md                       # Ana dokümantasyon
├── SETUP_GUIDE.md                  # Detaylı kurulum kılavuzu
├── requirements.txt                # Python bağımlılıkları ✅ INSTALLED
├── setup_nltk.py                   # NLTK kurulum scripti
│
├── data/                           # Veri klasörü
│   └── README.md                   # Veri indirme talimatları
│
├── notebooks/                      # Jupyter notebooks
│   └── 01_data_preprocessing.ipynb # Veri ön işleme
│
├── src/                            # Python scripts
│   ├── __init__.py
│   ├── train_model.py             # Model eğitimi
│   ├── evaluate_model.py          # Model değerlendirme
│   └── predict.py                 # Tahmin aracı
│
└── app/                            # Web uygulaması
    └── streamlit_app.py            # Streamlit UI
```

## 🚀 Hızlı Başlangıç (5 Adım)

### 1️⃣ NLTK Verilerini İndirin

```bash
python setup_nltk.py
```

### 2️⃣ IMDB Veri Setini Edinin

1. [Kaggle'dan IMDB Dataset'i indirin](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)
2. `IMDB Dataset.csv` dosyasını `data/imdb_reviews.csv` olarak kaydedin

### 3️⃣ Veriyi Hazırlayın

VS Code'da `notebooks/01_data_preprocessing.ipynb` dosyasını açın ve tüm hücreleri çalıştırın.

**veya**

```bash
jupyter notebook notebooks/01_data_preprocessing.ipynb
```

### 4️⃣ Modeli Eğitin

```bash
python src/train_model.py
```

⏱️ Beklenen süre: 2-5 dakika  
📊 Beklenen accuracy: ~88-90%

### 5️⃣ Streamlit Uygulamasını Başlatın

```bash
streamlit run app/streamlit_app.py
```

🌐 Tarayıcınızda `http://localhost:8501` otomatik açılacak!

---

## 🎯 Hızlı Komutlar

### Model İşlemleri

```bash
# Model eğitimi
python src/train_model.py

# Model değerlendirme (detaylı metrikler + grafikler)
python src/evaluate_model.py

# Tek tahmin
python src/predict.py "This movie was amazing!"

# İnteraktif tahmin modu
python src/predict.py
```

### Web Uygulaması

```bash
# Streamlit başlat
streamlit run app/streamlit_app.py

# Farklı port kullan
streamlit run app/streamlit_app.py --server.port 8502
```

---

## 📦 Kurulu Paketler

✅ pandas==2.2.2  
✅ numpy==1.26.4  
✅ scikit-learn==1.5.1  
✅ nltk==3.8.1  
✅ matplotlib==3.9.0  
✅ seaborn==0.13.2  
✅ streamlit==1.35.0  
✅ joblib==1.4.2  
✅ plotly==5.22.0

---

## 📝 Yapılması Gerekenler

- [ ] **NLTK verilerini indirin**: `python setup_nltk.py`
- [ ] **IMDB veri setini edinin** ve `data/imdb_reviews.csv` olarak kaydedin
- [ ] **Preprocessing notebook'unu çalıştırın**: `notebooks/01_data_preprocessing.ipynb`
- [ ] **Modeli eğitin**: `python src/train_model.py`
- [ ] **Streamlit uygulamasını test edin**: `streamlit run app/streamlit_app.py`
- [ ] **GitHub'a push edin**

---

## 🔧 Model Dosyaları (Eğitim Sonrası Oluşacak)

- `model.pkl` - Eğitilmiş Logistic Regression modeli
- `vectorizer.pkl` - TF-IDF vectorizer
- `model_metadata.pkl` - Model bilgileri
- `data/imdb_reviews_cleaned.csv` - Temizlenmiş veri

---

## 📊 Beklenen Performans

| Metrik     | Değer     |
|-----------|-----------|
| Accuracy  | ~88-90%   |
| Precision | ~88-90%   |
| Recall    | ~88-90%   |
| F1-Score  | ~88-90%   |
| ROC-AUC   | ~94-96%   |

---

## 🆘 Sorun mu Yaşıyorsunuz?

### "Model files not found"
```bash
python src/train_model.py
```

### "Data file not found"
1. IMDB veri setini Kaggle'dan indirin
2. `data/imdb_reviews.csv` olarak kaydedin
3. Preprocessing notebook'unu çalıştırın

### NLTK hataları
```bash
python setup_nltk.py
```

### Import hataları
```bash
pip install -r requirements.txt
```

---

## 📚 Daha Fazla Bilgi

Detaylı kurulum ve kullanım için:
- **SETUP_GUIDE.md** - Kapsamlı kılavuz
- **README.md** - Proje genel bakış

---

## 🎓 Sonraki Adımlar

1. ✅ Projeyi tamamlayın (yukarıdaki adımları takip edin)
2. 🧪 Farklı yorumları test edin
3. 📈 Model performansını analiz edin
4. 🚀 GitHub'a yükleyin
5. 💼 Portfolio'nuza ekleyin
6. 🌟 LinkedIn'de paylaşın

---

## 🤝 GitHub'a Yükleme

```bash
# Git init (henüz yapılmadıysa)
git init

# İlk commit
git add .
git commit -m "Initial commit: Movie Sentiment Analyzer project"

# Remote ekle
git remote add origin https://github.com/<username>/movie-sentiment-analyzer.git

# Push
git branch -M main
git push -u origin main
```

---

**Oluşturulma Tarihi:** 20 Ekim 2025  
**Python Versiyonu:** 3.13.5  
**Sanal Ortam:** ✅ Aktif (.venv)

---

**İyi çalışmalar! 🚀**
