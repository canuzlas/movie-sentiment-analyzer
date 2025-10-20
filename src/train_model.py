"""
train_model.py

Bu script IMDB film yorumları üzerinde sentiment analizi modeli eğitir.
Model ve vectorizer .pkl dosyası olarak kaydedilir.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os
from datetime import datetime


def load_data(filepath='data/imdb_reviews_cleaned.csv'):
    """
    Temizlenmiş veriyi yükle
    """
    print(f"Loading data from {filepath}...")
    df = pd.read_csv(filepath)
    print(f"Data loaded successfully! Shape: {df.shape}")
    print(f"Sentiment distribution:\n{df['sentiment'].value_counts()}")
    return df


def prepare_data(df, test_size=0.2, random_state=42):
    """
    Veriyi train ve test setlerine ayır
    """
    print(f"\nPreparing data...")
    X = df['review']
    y = df['sentiment']
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Train set size: {len(X_train)}")
    print(f"Test set size: {len(X_test)}")
    
    return X_train, X_test, y_train, y_test


def vectorize_text(X_train, X_test, max_features=5000, ngram_range=(1, 2)):
    """
    TF-IDF vektörizasyonu uygula
    """
    print(f"\nVectorizing text using TF-IDF...")
    print(f"Parameters: max_features={max_features}, ngram_range={ngram_range}")
    
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=2,
        max_df=0.8
    )
    
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    
    print(f"Vocabulary size: {len(vectorizer.vocabulary_)}")
    print(f"Train set shape: {X_train_vec.shape}")
    print(f"Test set shape: {X_test_vec.shape}")
    
    return vectorizer, X_train_vec, X_test_vec


def train_model(X_train_vec, y_train, max_iter=1000):
    """
    Logistic Regression modelini eğit
    """
    print(f"\nTraining Logistic Regression model...")
    
    model = LogisticRegression(
        max_iter=max_iter,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )
    
    model.fit(X_train_vec, y_train)
    
    print("Model training completed!")
    
    return model


def evaluate_model(model, X_train_vec, X_test_vec, y_train, y_test):
    """
    Model performansını değerlendir
    """
    print(f"\n{'='*60}")
    print("MODEL EVALUATION")
    print(f"{'='*60}")
    
    # Train accuracy
    y_train_pred = model.predict(X_train_vec)
    train_accuracy = accuracy_score(y_train, y_train_pred)
    print(f"\nTrain Accuracy: {train_accuracy:.4f}")
    
    # Test accuracy
    y_test_pred = model.predict(X_test_vec)
    test_accuracy = accuracy_score(y_test, y_test_pred)
    print(f"Test Accuracy: {test_accuracy:.4f}")
    
    # Classification report
    print(f"\n{'='*60}")
    print("Classification Report (Test Set):")
    print(f"{'='*60}")
    print(classification_report(y_test, y_test_pred))
    
    # Confusion matrix
    print(f"{'='*60}")
    print("Confusion Matrix (Test Set):")
    print(f"{'='*60}")
    cm = confusion_matrix(y_test, y_test_pred)
    print(cm)
    
    return {
        'train_accuracy': train_accuracy,
        'test_accuracy': test_accuracy,
        'classification_report': classification_report(y_test, y_test_pred),
        'confusion_matrix': cm
    }


def save_model(model, vectorizer, model_path='model.pkl', vectorizer_path='vectorizer.pkl'):
    """
    Model ve vectorizer'ı kaydet
    """
    print(f"\nSaving model and vectorizer...")
    
    joblib.dump(model, model_path)
    print(f"Model saved to: {model_path}")
    
    joblib.dump(vectorizer, vectorizer_path)
    print(f"Vectorizer saved to: {vectorizer_path}")
    
    # Save metadata
    metadata = {
        'train_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'model_type': 'LogisticRegression',
        'vectorizer_type': 'TfidfVectorizer',
        'max_features': vectorizer.max_features,
        'ngram_range': vectorizer.ngram_range
    }
    
    joblib.dump(metadata, 'model_metadata.pkl')
    print(f"Metadata saved to: model_metadata.pkl")


def main():
    """
    Ana eğitim pipeline'ı
    """
    print(f"\n{'='*60}")
    print("MOVIE SENTIMENT ANALYZER - MODEL TRAINING")
    print(f"{'='*60}")
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    try:
        # 1. Veriyi yükle
        df = load_data('data/imdb_reviews_cleaned.csv')
        
        # 2. Veriyi hazırla
        X_train, X_test, y_train, y_test = prepare_data(df)
        
        # 3. Metni vektörize et
        vectorizer, X_train_vec, X_test_vec = vectorize_text(X_train, X_test)
        
        # 4. Modeli eğit
        model = train_model(X_train_vec, y_train)
        
        # 5. Modeli değerlendir
        results = evaluate_model(model, X_train_vec, X_test_vec, y_train, y_test)
        
        # 6. Model ve vectorizer'ı kaydet
        save_model(model, vectorizer)
        
        print(f"\n{'='*60}")
        print("✅ TRAINING COMPLETED SUCCESSFULLY!")
        print(f"{'='*60}")
        print(f"Final Test Accuracy: {results['test_accuracy']:.4f}")
        print(f"\nYou can now:")
        print(f"1. Run 'python src/evaluate_model.py' to see detailed evaluation")
        print(f"2. Run 'python src/predict.py \"Your review here\"' to make predictions")
        print(f"3. Run 'streamlit run app/streamlit_app.py' to launch the web app")
        
    except FileNotFoundError:
        print("\n❌ ERROR: Data file not found!")
        print("Please make sure 'data/imdb_reviews_cleaned.csv' exists.")
        print("Run the notebook 'notebooks/01_data_preprocessing.ipynb' first to prepare the data.")
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        raise


if __name__ == "__main__":
    main()
