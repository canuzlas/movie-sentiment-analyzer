"""
predict.py

Bu script eğitilmiş modeli kullanarak yeni film yorumları üzerinde
sentiment tahmini yapar.

Kullanım:
    python src/predict.py "This movie was amazing!"
    python src/predict.py "Terrible acting and boring plot."
"""

import sys
import joblib
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk


def download_nltk_data():
    """
    Gerekli NLTK verilerini indir
    """
    try:
        nltk.data.find('corpora/stopwords')
        nltk.data.find('corpora/wordnet')
    except LookupError:
        print("Downloading required NLTK data...")
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('omw-1.4', quiet=True)


def clean_text(text):
    """
    Metni temizle ve ön işle
    """
    # Initialize lemmatizer and stopwords
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    
    # Convert to lowercase
    text = str(text).lower()
    
    # Remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+', '', text)
    
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Tokenize
    words = text.split()
    
    # Remove stopwords and lemmatize
    words = [lemmatizer.lemmatize(word) for word in words if word not in stop_words]
    
    # Join back to string
    return ' '.join(words)


def load_model():
    """
    Model ve vectorizer'ı yükle
    """
    try:
        model = joblib.load('model.pkl')
        vectorizer = joblib.load('vectorizer.pkl')
        return model, vectorizer
    except FileNotFoundError:
        print("❌ ERROR: Model files not found!")
        print("Please train the model first by running: python src/train_model.py")
        sys.exit(1)


def predict_sentiment(text, model, vectorizer, show_probability=True):
    """
    Verilen metin için sentiment tahmini yap
    """
    # Clean the text
    cleaned_text = clean_text(text)
    
    if len(cleaned_text.strip()) == 0:
        print("⚠️  Warning: Text is too short or contains no meaningful words.")
        return None
    
    # Vectorize
    text_vec = vectorizer.transform([cleaned_text])
    
    # Predict
    prediction = model.predict(text_vec)[0]
    probabilities = model.predict_proba(text_vec)[0]
    
    # Get confidence
    if prediction == 'positive':
        confidence = probabilities[1]
        emoji = "😊"
    else:
        confidence = probabilities[0]
        emoji = "😞"
    
    # Display results
    print(f"\n{'='*60}")
    print("SENTIMENT ANALYSIS RESULT")
    print(f"{'='*60}")
    print(f"\nOriginal Review:")
    print(f"  {text}")
    print(f"\nPrediction: {prediction.upper()} {emoji}")
    print(f"Confidence: {confidence:.2%}")
    
    if show_probability:
        print(f"\nProbability Distribution:")
        print(f"  Negative: {probabilities[0]:.2%}")
        print(f"  Positive: {probabilities[1]:.2%}")
    
    print(f"{'='*60}\n")
    
    return {
        'prediction': prediction,
        'confidence': confidence,
        'probabilities': {
            'negative': probabilities[0],
            'positive': probabilities[1]
        }
    }


def interactive_mode(model, vectorizer):
    """
    Etkileşimli mod - kullanıcıdan sürekli input al
    """
    print(f"\n{'='*60}")
    print("INTERACTIVE SENTIMENT ANALYSIS MODE")
    print(f"{'='*60}")
    print("\nEnter movie reviews to analyze sentiment.")
    print("Type 'quit' or 'exit' to stop.\n")
    
    while True:
        try:
            review = input("Enter review: ").strip()
            
            if review.lower() in ['quit', 'exit', 'q']:
                print("\nExiting interactive mode. Goodbye! 👋")
                break
            
            if not review:
                print("⚠️  Please enter a review.\n")
                continue
            
            predict_sentiment(review, model, vectorizer)
            
        except KeyboardInterrupt:
            print("\n\nExiting interactive mode. Goodbye! 👋")
            break
        except Exception as e:
            print(f"❌ Error: {str(e)}\n")


def main():
    """
    Ana tahmin fonksiyonu
    """
    # Download required NLTK data
    download_nltk_data()
    
    # Load model and vectorizer
    print("Loading model...")
    model, vectorizer = load_model()
    print("Model loaded successfully! ✓")
    
    # Check if review provided as command line argument
    if len(sys.argv) > 1:
        # Single prediction mode
        review = ' '.join(sys.argv[1:])
        predict_sentiment(review, model, vectorizer)
    else:
        # Interactive mode
        interactive_mode(model, vectorizer)


if __name__ == "__main__":
    main()
