"""
streamlit_app.py

Streamlit web uygulaması - Movie Sentiment Analyzer
Film yorumlarını analiz ederek pozitif veya negatif duyguyu tahmin eder.
"""

import streamlit as st
import joblib
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import nltk
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px


# Page configuration
st.set_page_config(
    page_title="Movie Sentiment Analyzer",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded"
)


@st.cache_resource
def download_nltk_data():
    """
    Gerekli NLTK verilerini indir (cache ile)
    """
    try:
        nltk.data.find('corpora/stopwords')
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('stopwords', quiet=True)
        nltk.download('wordnet', quiet=True)
        nltk.download('omw-1.4', quiet=True)


@st.cache_resource
def load_model():
    """
    Model ve vectorizer'ı yükle (cache ile)
    """
    try:
        model = joblib.load('model.pkl')
        vectorizer = joblib.load('vectorizer.pkl')
        return model, vectorizer
    except FileNotFoundError:
        st.error("❌ Model files not found! Please train the model first.")
        st.stop()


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


def predict_sentiment(text, model, vectorizer):
    """
    Sentiment tahmini yap
    """
    # Clean the text
    cleaned_text = clean_text(text)
    
    if len(cleaned_text.strip()) == 0:
        return None, None, None
    
    # Vectorize
    text_vec = vectorizer.transform([cleaned_text])
    
    # Predict
    prediction = model.predict(text_vec)[0]
    probabilities = model.predict_proba(text_vec)[0]
    
    # Get confidence
    if prediction == 'positive':
        confidence = probabilities[1]
    else:
        confidence = probabilities[0]
    
    return prediction, confidence, probabilities


def create_probability_gauge(probabilities):
    """
    Olasılık göstergesi oluştur
    """
    fig = go.Figure(go.Indicator(
        mode = "gauge+number+delta",
        value = probabilities[1] * 100,
        domain = {'x': [0, 1], 'y': [0, 1]},
        title = {'text': "Positive Probability", 'font': {'size': 24}},
        delta = {'reference': 50, 'increasing': {'color': "green"}, 'decreasing': {'color': "red"}},
        gauge = {
            'axis': {'range': [None, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
            'bar': {'color': "darkblue"},
            'bgcolor': "white",
            'borderwidth': 2,
            'bordercolor': "gray",
            'steps': [
                {'range': [0, 30], 'color': '#ffcccc'},
                {'range': [30, 70], 'color': '#ffffcc'},
                {'range': [70, 100], 'color': '#ccffcc'}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': 50
            }
        }
    ))
    
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=60, b=20))
    return fig


def create_probability_bar(probabilities):
    """
    Olasılık bar chart oluştur
    """
    df = pd.DataFrame({
        'Sentiment': ['Negative', 'Positive'],
        'Probability': [probabilities[0] * 100, probabilities[1] * 100]
    })
    
    colors = ['#ff6b6b', '#51cf66']
    
    fig = px.bar(df, x='Sentiment', y='Probability', 
                 color='Sentiment',
                 color_discrete_map={'Negative': colors[0], 'Positive': colors[1]},
                 text='Probability')
    
    fig.update_traces(texttemplate='%{text:.2f}%', textposition='outside')
    fig.update_layout(
        showlegend=False,
        yaxis_title="Probability (%)",
        yaxis_range=[0, 105],
        height=300,
        margin=dict(l=20, r=20, t=20, b=20)
    )
    
    return fig


def main():
    """
    Ana Streamlit uygulaması
    """
    # Load NLTK data and model
    download_nltk_data()
    model, vectorizer = load_model()
    
    # Header
    st.title("🎬 Movie Sentiment Analyzer")
    st.markdown("### Analyze movie reviews and predict sentiment (Positive or Negative)")
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("ℹ️ About")
        st.info(
            """
            This app uses Machine Learning to analyze movie reviews 
            and predict whether the sentiment is **Positive** 😊 or **Negative** 😞.
            
            **Model**: Logistic Regression  
            **Vectorization**: TF-IDF  
            **Dataset**: IMDB 50K Movie Reviews
            """
        )
        
        st.header("📊 Model Info")
        try:
            metadata = joblib.load('model_metadata.pkl')
            st.write(f"**Model**: {metadata.get('model_type', 'N/A')}")
            st.write(f"**Vectorizer**: {metadata.get('vectorizer_type', 'N/A')}")
            st.write(f"**Max Features**: {metadata.get('max_features', 'N/A')}")
            st.write(f"**N-gram Range**: {metadata.get('ngram_range', 'N/A')}")
            st.write(f"**Trained**: {metadata.get('train_date', 'N/A')}")
        except:
            st.write("No metadata available")
        
        st.header("🔗 Links")
        st.markdown("[GitHub Repository](https://github.com/mcuzlas/movie-sentiment-analyzer)")
        st.markdown("[Dataset Source](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews)")
    
    # Main content
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("📝 Enter Your Review")
        user_input = st.text_area(
            "Type or paste a movie review here:",
            height=200,
            placeholder="Example: This movie was absolutely amazing! The acting was superb and the plot kept me engaged throughout."
        )
        
        analyze_button = st.button("🔍 Analyze Sentiment", type="primary", use_container_width=True)
    
    with col2:
        st.header("💡 Examples")
        if st.button("Positive Example 1"):
            st.session_state.example_text = "This movie was amazing! I loved every minute of it. The acting was superb and the story was captivating."
        if st.button("Positive Example 2"):
            st.session_state.example_text = "One of the best films I've ever seen. Brilliant cinematography and outstanding performances."
        if st.button("Negative Example 1"):
            st.session_state.example_text = "Terrible movie. The acting was awful and the plot made no sense. Complete waste of time."
        if st.button("Negative Example 2"):
            st.session_state.example_text = "Boring and predictable. I fell asleep halfway through. Not recommended at all."
        
        if 'example_text' in st.session_state:
            user_input = st.session_state.example_text
            st.text_area("Selected example:", value=user_input, height=150, disabled=True)
    
    # Analysis
    if analyze_button and user_input:
        with st.spinner("Analyzing..."):
            prediction, confidence, probabilities = predict_sentiment(user_input, model, vectorizer)
            
            if prediction is None:
                st.warning("⚠️ The review is too short or contains no meaningful words. Please try again.")
            else:
                st.markdown("---")
                st.header("📊 Analysis Results")
                
                # Result display
                col1, col2, col3 = st.columns([1, 1, 1])
                
                with col1:
                    if prediction == 'positive':
                        st.success(f"### 😊 POSITIVE")
                    else:
                        st.error(f"### 😞 NEGATIVE")
                
                with col2:
                    st.metric(label="Confidence", value=f"{confidence:.1%}")
                
                with col3:
                    st.metric(label="Review Length", value=f"{len(user_input.split())} words")
                
                # Visualizations
                st.markdown("---")
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader("Probability Gauge")
                    st.plotly_chart(create_probability_gauge(probabilities), use_container_width=True)
                
                with col2:
                    st.subheader("Probability Distribution")
                    st.plotly_chart(create_probability_bar(probabilities), use_container_width=True)
                
                # Detailed probabilities
                st.markdown("---")
                st.subheader("Detailed Probabilities")
                prob_col1, prob_col2 = st.columns(2)
                
                with prob_col1:
                    st.metric(
                        label="Negative Probability",
                        value=f"{probabilities[0]:.2%}",
                        delta=f"{probabilities[0] - 0.5:.2%}" if probabilities[0] > 0.5 else None
                    )
                
                with prob_col2:
                    st.metric(
                        label="Positive Probability",
                        value=f"{probabilities[1]:.2%}",
                        delta=f"{probabilities[1] - 0.5:.2%}" if probabilities[1] > 0.5 else None
                    )
    
    elif analyze_button and not user_input:
        st.warning("⚠️ Please enter a review to analyze.")
    
    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center'>
            <p>Made with ❤️ using Streamlit and scikit-learn</p>
            <p>© 2025 Movie Sentiment Analyzer</p>
        </div>
        """,
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
