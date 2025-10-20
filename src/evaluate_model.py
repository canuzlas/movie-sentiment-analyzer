"""
evaluate_model.py

Bu script eğitilmiş modeli detaylı bir şekilde değerlendirir ve
performans metriklerini görselleştirir.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score,
    classification_report, 
    confusion_matrix,
    roc_curve,
    roc_auc_score
)
import joblib
import os


def load_model_and_data():
    """
    Model, vectorizer ve test verisini yükle
    """
    print("Loading model and data...")
    
    # Load model and vectorizer
    model = joblib.load('model.pkl')
    vectorizer = joblib.load('vectorizer.pkl')
    
    # Load cleaned data
    df = pd.read_csv('data/imdb_reviews_cleaned.csv')
    
    # Use same split as training (same random_state)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        df['review'], df['sentiment'], 
        test_size=0.2, 
        random_state=42, 
        stratify=df['sentiment']
    )
    
    # Vectorize
    X_test_vec = vectorizer.transform(X_test)
    
    print("Data loaded successfully!")
    print(f"Test set size: {len(X_test)}")
    
    return model, vectorizer, X_test, X_test_vec, y_test


def calculate_metrics(model, X_test_vec, y_test):
    """
    Detaylı performans metrikleri hesapla
    """
    print(f"\n{'='*60}")
    print("CALCULATING PERFORMANCE METRICS")
    print(f"{'='*60}")
    
    # Predictions
    y_pred = model.predict(X_test_vec)
    y_pred_proba = model.predict_proba(X_test_vec)
    
    # Binary labels for ROC curve
    y_test_binary = (y_test == 'positive').astype(int)
    y_pred_proba_positive = y_pred_proba[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, pos_label='positive')
    recall = recall_score(y_test, y_pred, pos_label='positive')
    f1 = f1_score(y_test, y_pred, pos_label='positive')
    roc_auc = roc_auc_score(y_test_binary, y_pred_proba_positive)
    
    metrics = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc
    }
    
    # Print metrics
    print(f"\nAccuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1-Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    
    return metrics, y_pred, y_pred_proba


def plot_confusion_matrix(y_test, y_pred):
    """
    Confusion matrix görselleştir
    """
    print("\nGenerating confusion matrix...")
    
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Negative', 'Positive'],
                yticklabels=['Negative', 'Positive'],
                cbar_kws={'label': 'Count'})
    
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=12)
    plt.xlabel('Predicted Label', fontsize=12)
    plt.tight_layout()
    
    # Save figure
    os.makedirs('outputs', exist_ok=True)
    plt.savefig('outputs/confusion_matrix.png', dpi=300, bbox_inches='tight')
    print("Confusion matrix saved to: outputs/confusion_matrix.png")
    
    plt.show()


def plot_roc_curve(y_test, y_pred_proba):
    """
    ROC curve görselleştir
    """
    print("\nGenerating ROC curve...")
    
    # Binary labels
    y_test_binary = (y_test == 'positive').astype(int)
    y_pred_proba_positive = y_pred_proba[:, 1]
    
    # Calculate ROC curve
    fpr, tpr, thresholds = roc_curve(y_test_binary, y_pred_proba_positive)
    roc_auc = roc_auc_score(y_test_binary, y_pred_proba_positive)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
             label='Random Classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve', 
              fontsize=16, fontweight='bold', pad=20)
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    
    # Save figure
    plt.savefig('outputs/roc_curve.png', dpi=300, bbox_inches='tight')
    print("ROC curve saved to: outputs/roc_curve.png")
    
    plt.show()


def plot_prediction_distribution(y_pred_proba):
    """
    Tahmin olasılıkları dağılımını görselleştir
    """
    print("\nGenerating prediction distribution...")
    
    positive_proba = y_pred_proba[:, 1]
    
    plt.figure(figsize=(10, 6))
    plt.hist(positive_proba, bins=50, edgecolor='black', alpha=0.7, color='skyblue')
    plt.axvline(x=0.5, color='red', linestyle='--', linewidth=2, 
                label='Decision Threshold (0.5)')
    
    plt.xlabel('Predicted Probability (Positive)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.title('Distribution of Prediction Probabilities', 
              fontsize=16, fontweight='bold', pad=20)
    plt.legend(fontsize=10)
    plt.grid(alpha=0.3, axis='y')
    plt.tight_layout()
    
    # Save figure
    plt.savefig('outputs/prediction_distribution.png', dpi=300, bbox_inches='tight')
    print("Prediction distribution saved to: outputs/prediction_distribution.png")
    
    plt.show()


def show_sample_predictions(model, vectorizer, X_test, y_test, n_samples=5):
    """
    Örnek tahminleri göster
    """
    print(f"\n{'='*60}")
    print(f"SAMPLE PREDICTIONS (Showing {n_samples} examples)")
    print(f"{'='*60}")
    
    # Get random samples
    indices = np.random.choice(len(X_test), n_samples, replace=False)
    
    for i, idx in enumerate(indices):
        review = X_test.iloc[idx]
        true_label = y_test.iloc[idx]
        
        # Make prediction
        review_vec = vectorizer.transform([review])
        pred_label = model.predict(review_vec)[0]
        pred_proba = model.predict_proba(review_vec)[0]
        
        # Get probability for predicted class
        if pred_label == 'positive':
            confidence = pred_proba[1]
        else:
            confidence = pred_proba[0]
        
        # Display
        print(f"\n--- Sample {i+1} ---")
        print(f"Review: {review[:100]}...")
        print(f"True Sentiment: {true_label.upper()}")
        print(f"Predicted: {pred_label.upper()} (Confidence: {confidence:.2%})")
        
        if pred_label == true_label:
            print("✅ Correct prediction!")
        else:
            print("❌ Incorrect prediction!")


def print_classification_report(y_test, y_pred):
    """
    Detaylı classification report yazdır
    """
    print(f"\n{'='*60}")
    print("DETAILED CLASSIFICATION REPORT")
    print(f"{'='*60}")
    print(classification_report(y_test, y_pred, target_names=['Negative', 'Positive']))


def main():
    """
    Ana değerlendirme pipeline'ı
    """
    print(f"\n{'='*60}")
    print("MOVIE SENTIMENT ANALYZER - MODEL EVALUATION")
    print(f"{'='*60}")
    
    try:
        # Load model and data
        model, vectorizer, X_test, X_test_vec, y_test = load_model_and_data()
        
        # Calculate metrics
        metrics, y_pred, y_pred_proba = calculate_metrics(model, X_test_vec, y_test)
        
        # Print detailed classification report
        print_classification_report(y_test, y_pred)
        
        # Visualizations
        plot_confusion_matrix(y_test, y_pred)
        plot_roc_curve(y_test, y_pred_proba)
        plot_prediction_distribution(y_pred_proba)
        
        # Show sample predictions
        show_sample_predictions(model, vectorizer, X_test, y_test, n_samples=5)
        
        print(f"\n{'='*60}")
        print("✅ EVALUATION COMPLETED SUCCESSFULLY!")
        print(f"{'='*60}")
        print(f"\nAll visualizations saved to 'outputs/' directory")
        print(f"\nModel Performance Summary:")
        print(f"  - Accuracy:  {metrics['accuracy']:.4f}")
        print(f"  - Precision: {metrics['precision']:.4f}")
        print(f"  - Recall:    {metrics['recall']:.4f}")
        print(f"  - F1-Score:  {metrics['f1_score']:.4f}")
        print(f"  - ROC-AUC:   {metrics['roc_auc']:.4f}")
        
    except FileNotFoundError as e:
        print(f"\n❌ ERROR: Required file not found!")
        print(f"Please make sure you have:")
        print(f"  1. Trained the model (run: python src/train_model.py)")
        print(f"  2. Prepared the data (run the preprocessing notebook)")
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        raise


if __name__ == "__main__":
    main()
