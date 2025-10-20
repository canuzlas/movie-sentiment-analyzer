# 🎬 Movie Sentiment Analyzer - Kurulum ve Kullanım Kılavuzu

## 📋 İçindekiler

1. [Proje Genel Bakış](#proje-genel-bakış)
2. [Kurulum Adımları](#kurulum-adımları)
3. [Veri Hazırlama](#veri-hazırlama)
4. [Model Eğitimi](#model-eğitimi)
5. [Model Değerlendirme](#model-değerlendirme)
6. [Tahmin Yapma](#tahmin-yapma)
7. [Web Uygulaması](#web-uygulaması)
8. [Sorun Giderme](#sorun-giderme)

---

## 🎯 Proje Genel Bakış

Bu proje, IMDB film yorumlarını analiz ederek **pozitif** veya **negatif** duyguyu tahmin eden bir makine öğrenmesi uygulamasıdır.

### Özellikler
- ✅ 50,000 film yorumu üzerinde eğitilmiş model
- ✅ TF-IDF vektörizasyon
- ✅ Logistic Regression sınıflandırıcı
- ✅ Etkileşimli Streamlit web arayüzü
- ✅ Komut satırı tahmin aracı
- ✅ Detaylı model değerlendirme ve görselleştirme

---

## 🚀 Kurulum Adımları

### 1. Repository'yi Klonlayın

```bash
git clone https://github.com/<username>/movie-sentiment-analyzer.git
cd movie-sentiment-analyzer
```

### 2. Sanal Ortam Oluşturun

**macOS/Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
```

**Windows:**
```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Gerekli Paketleri Yükleyin

```bash
pip install -r requirements.txt
```

### 4. NLTK Verilerini İndirin

```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

---

## 📊 Veri Hazırlama

### Adım 1: Veri Setini İndirin

1. [Kaggle - IMDB Dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) sayfasına gidin
2. Veri setini indirin (`IMDB Dataset.csv`)
3. Dosyayı `data/imdb_reviews.csv` olarak kaydedin

### Adım 2: Veriyi Temizleyin

Jupyter Notebook'u açın ve ön işleme adımlarını çalıştırın:

```bash
jupyter notebook notebooks/01_data_preprocessing.ipynb
```

**veya VS Code'da:**
1. `notebooks/01_data_preprocessing.ipynb` dosyasını açın
2. Tüm hücreleri sırayla çalıştırın (Shift + Enter)

Bu adım:
- Veriyi yükler
- Metinleri temizler (lowercase, stopwords kaldırma, lemmatization)
- Görselleştirmeler oluşturur
- Temizlenmiş veriyi `data/imdb_reviews_cleaned.csv` olarak kaydeder

---

## 🧠 Model Eğitimi

Temizlenmiş veri hazır olduktan sonra modeli eğitin:

```bash
python src/train_model.py
```

Bu script:
1. ✅ Temizlenmiş veriyi yükler
2. ✅ Veriyi train/test olarak ayırır (%80 train, %20 test)
3. ✅ TF-IDF vektörizasyonu uygular
4. ✅ Logistic Regression modelini eğitir
5. ✅ Model performansını test eder
6. ✅ Model ve vectorizer'ı kaydeder (`model.pkl`, `vectorizer.pkl`)

### Beklenen Çıktı:
```
Loading data from data/imdb_reviews_cleaned.csv...
Data loaded successfully! Shape: (50000, 2)

Train set size: 40000
Test set size: 10000

Vectorizing text using TF-IDF...
Vocabulary size: 5000

Training Logistic Regression model...
Model training completed!

Test Accuracy: 0.8950
✅ TRAINING COMPLETED SUCCESSFULLY!
```

---

## 📈 Model Değerlendirme

Modelin detaylı performans analizini görmek için:

```bash
python src/evaluate_model.py
```

Bu script:
- ✅ Accuracy, Precision, Recall, F1-Score hesaplar
- ✅ Confusion Matrix oluşturur
- ✅ ROC Curve çizer
- ✅ Tahmin olasılıkları dağılımını gösterir
- ✅ Örnek tahminler gösterir
- ✅ Tüm görselleştirmeleri `outputs/` klasörüne kaydeder

### Çıktılar:
- `outputs/confusion_matrix.png`
- `outputs/roc_curve.png`
- `outputs/prediction_distribution.png`

---

## 🔮 Tahmin Yapma

### Komut Satırından Tek Tahmin

```bash
python src/predict.py "This movie was amazing, I loved it!"
```

### Etkileşimli Mod

```bash
python src/predict.py
```

Ardından sürekli olarak yorum girebilir ve tahminleri görebilirsiniz. Çıkmak için `quit` veya `exit` yazın.

### Örnek Kullanım:

```bash
$ python src/predict.py "Terrible acting and boring plot"

============================================================
SENTIMENT ANALYSIS RESULT
============================================================

Original Review:
  Terrible acting and boring plot

Prediction: NEGATIVE 😞
Confidence: 92.34%

Probability Distribution:
  Negative: 92.34%
  Positive: 7.66%
============================================================
```

---

## 🌐 Web Uygulaması

Streamlit web arayüzünü başlatın:

```bash
streamlit run app/streamlit_app.py
```

Tarayıcınızda otomatik olarak açılacaktır (genellikle `http://localhost:8501`).

### Özellikler:
- 📝 Metin alanına yorum girin
- 🔍 "Analyze Sentiment" butonuna tıklayın
- 📊 Sonuçları ve görselleştirmeleri görün
- 💡 Örnek yorumları deneyin
- 📈 Olasılık dağılımlarını inceleyin

### Web Uygulaması Ekran Görüntüsü:
- Sentiment tahmini (Positive/Negative)
- Güven skoru
- Olasılık göstergesi (gauge)
- Bar chart görselleştirme
- Detaylı olasılık metrikleri

---

## 🐛 Sorun Giderme

### Hata: "Model files not found"

**Çözüm:**
```bash
python src/train_model.py
```
Önce modeli eğitmeniz gerekiyor.

---

### Hata: "Data file not found"

**Çözüm:**
1. IMDB veri setini indirin
2. `data/imdb_reviews.csv` olarak kaydedin
3. Preprocessing notebook'unu çalıştırın

---

### Hata: "Import 'nltk' could not be resolved"

**Çözüm:**
```bash
pip install nltk
python -c "import nltk; nltk.download('all')"
```

---

### NLTK Data Hatası

**Çözüm:**
```bash
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt'); nltk.download('wordnet'); nltk.download('omw-1.4')"
```

---

### Streamlit Port Çakışması

Eğer port 8501 meşgulse:
```bash
streamlit run app/streamlit_app.py --server.port 8502
```

---

## 📁 Proje Yapısı

```
movie-sentiment-analyzer/
├── data/                           # Veri dosyaları
│   ├── README.md
│   ├── imdb_reviews.csv           # Ham veri (manuel)
│   └── imdb_reviews_cleaned.csv   # Temizlenmiş veri (oto)
├── notebooks/                      # Jupyter notebooks
│   └── 01_data_preprocessing.ipynb
├── src/                            # Python scripts
│   ├── __init__.py
│   ├── train_model.py             # Model eğitimi
│   ├── evaluate_model.py          # Model değerlendirme
│   └── predict.py                 # Tahmin aracı
├── app/                            # Web uygulaması
│   └── streamlit_app.py
├── outputs/                        # Görselleştirmeler (oto)
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   └── prediction_distribution.png
├── requirements.txt                # Python bağımlılıkları
├── README.md                       # Proje dokümantasyonu
├── SETUP_GUIDE.md                 # Bu dosya
├── .gitignore                      # Git ignore kuralları
├── model.pkl                       # Eğitilmiş model (oto)
├── vectorizer.pkl                  # TF-IDF vectorizer (oto)
└── model_metadata.pkl              # Model metadata (oto)
```

---

## 🎓 Öğrenme Kaynakları

### Makine Öğrenmesi
- [Scikit-learn Documentation](https://scikit-learn.org/)
- [TF-IDF Explained](https://en.wikipedia.org/wiki/Tf%E2%80%93idf)
- [Logistic Regression Tutorial](https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression)

### Natural Language Processing
- [NLTK Documentation](https://www.nltk.org/)
- [Text Preprocessing Guide](https://www.nltk.org/book/)

### Streamlit
- [Streamlit Documentation](https://docs.streamlit.io/)
- [Streamlit Gallery](https://streamlit.io/gallery)

---

## 📝 Geliştirme Önerileri

Projeyi geliştirebileceğiniz bazı fikirler:

1. **Daha Gelişmiş Modeller:**
   - Deep Learning (LSTM, BERT)
   - Ensemble methods
   - XGBoost, LightGBM

2. **Ek Özellikler:**
   - Çoklu sınıf tahmini (1-5 yıldız)
   - Aspect-based sentiment analysis
   - Duygu yoğunluğu skorlama

3. **Web Arayüzü:**
   - Batch prediction (CSV yükleme)
   - Model karşılaştırma
   - Gerçek zamanlı grafik güncelleme

4. **API Geliştirme:**
   - FastAPI endpoint
   - Docker containerization
   - Cloud deployment

---

## ✅ Kontrol Listesi

Projeyi tamamlamak için:

- [ ] Repository klonlandı
- [ ] Sanal ortam oluşturuldu ve aktif edildi
- [ ] Gerekli paketler yüklendi
- [ ] NLTK verileri indirildi
- [ ] IMDB veri seti indirildi ve `data/` klasörüne eklendi
- [ ] Preprocessing notebook çalıştırıldı
- [ ] Model eğitildi (`train_model.py`)
- [ ] Model değerlendirildi (`evaluate_model.py`)
- [ ] Tahmin aracı test edildi (`predict.py`)
- [ ] Streamlit uygulaması çalıştırıldı
- [ ] README.md güncellendi
- [ ] GitHub'a push edildi

---

## 🤝 Katkıda Bulunma

1. Fork edin
2. Feature branch oluşturun (`git checkout -b feature/AmazingFeature`)
3. Değişikliklerinizi commit edin (`git commit -m 'Add some AmazingFeature'`)
4. Branch'inizi push edin (`git push origin feature/AmazingFeature`)
5. Pull Request oluşturun

---

## 📧 İletişim

Sorularınız için GitHub Issues kullanabilirsiniz.

---

## 🎉 Tebrikler!

Başarılı bir şekilde bir sentiment analysis projesi geliştirdiniz! 🚀

**Sonraki Adımlar:**
1. Modeli farklı veri setleri ile deneyin
2. Hyperparameter tuning yapın
3. Sonuçları LinkedIn/GitHub'da paylaşın
4. Portfolio'nuza ekleyin

---

**Proje Sahibi:** [@mcuzlas](https://github.com/mcuzlas)  
**Lisans:** MIT  
**Son Güncelleme:** 2025
