#!/usr/bin/env python3
"""
setup_nltk.py

NLTK verilerini indirmek için hızlı kurulum scripti
"""

import nltk
import sys


def download_nltk_data():
    """
    Gerekli NLTK verilerini indir
    """
    print("=" * 60)
    print("NLTK Data Downloader")
    print("=" * 60)
    print("\nİndiriliyor...")
    
    packages = [
        'stopwords',
        'punkt',
        'wordnet',
        'omw-1.4'
    ]
    
    success = True
    
    for package in packages:
        try:
            print(f"\n📦 {package} indiriliyor...")
            nltk.download(package, quiet=False)
            print(f"✅ {package} başarıyla indirildi!")
        except Exception as e:
            print(f"❌ {package} indirilemedi: {str(e)}")
            success = False
    
    print("\n" + "=" * 60)
    
    if success:
        print("✅ Tüm NLTK verileri başarıyla indirildi!")
        print("\nArtık şu adımları takip edebilirsiniz:")
        print("1. IMDB veri setini data/imdb_reviews.csv olarak ekleyin")
        print("2. Preprocessing notebook'unu çalıştırın")
        print("3. Model eğitimi için: python src/train_model.py")
    else:
        print("⚠️ Bazı paketler indirilemedi. Lütfen tekrar deneyin.")
        sys.exit(1)
    
    print("=" * 60)


if __name__ == "__main__":
    download_nltk_data()
