# Data Directory

## IMDB Dataset

Bu klasör IMDB film yorumları veri setini içermelidir.

### Veri Setini İndirme

1. [Kaggle - IMDB Dataset](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) adresine gidin
2. Veri setini indirin (`IMDB Dataset.csv`)
3. İndirdiğiniz dosyayı bu klasöre `imdb_reviews.csv` adıyla kaydedin

### Beklenen Dosya Yapısı

```
data/
├── README.md                    (Bu dosya)
├── imdb_reviews.csv            (Ham veri - manuel olarak eklenmeli)
└── imdb_reviews_cleaned.csv    (Temizlenmiş veri - preprocessing sonrası oluşur)
```

### Veri Seti Özellikleri

- **Toplam Yorum**: 50,000
- **Kolonlar**: 
  - `review`: Film yorumu metni
  - `sentiment`: Duygu etiketi (positive/negative)
- **Dağılım**: %50 positive, %50 negative (dengeli)

### Notlar

- `imdb_reviews.csv` dosyası `.gitignore` tarafından hariç tutulmuştur
- Veri setini GitHub'a yüklemek yerine, kullanıcılar bunu manuel olarak indirmelidir
- Preprocessing notebook'u çalıştırıldığında `imdb_reviews_cleaned.csv` otomatik oluşturulur
