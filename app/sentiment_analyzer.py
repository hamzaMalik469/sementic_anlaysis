import os
import joblib
import numpy as np
from textblob import TextBlob
from app.preprocessor import TextPreprocessor


class SentimentAnalyzer:
    """
    Sentiment Analysis Module
    Classifies text as Positive, Negative, or Neutral
    """

    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.model = None
        self.vectorizer = None
        self.model_loaded = False

        # Try to load trained model
        self._load_model()

    def _load_model(self):
        """Load trained ML model and vectorizer"""
        model_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)), 'ml_model'
        )
        model_path = os.path.join(model_dir, 'sentiment_model.pkl')
        vectorizer_path = os.path.join(model_dir, 'tfidf_vectorizer.pkl')

        try:
            if os.path.exists(model_path) and os.path.exists(vectorizer_path):
                self.model = joblib.load(model_path)
                self.vectorizer = joblib.load(vectorizer_path)
                self.model_loaded = True
                print("✅ ML Model loaded successfully")
            else:
                print("⚠️ ML Model not found. Using TextBlob fallback.")
                self.model_loaded = False
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            self.model_loaded = False

    def analyze_with_ml(self, text):
        """
        Analyze sentiment using trained ML model

        Args:
            text (str): Input text

        Returns:
            dict: Sentiment results
        """
        # Preprocess
        cleaned_text = self.preprocessor.preprocess(text)

        if not cleaned_text:
            return self._empty_result()

        # Vectorize
        text_vector = self.vectorizer.transform([cleaned_text])

        # Predict
        prediction = self.model.predict(text_vector)[0]

        # Get probability scores
        try:
            probabilities = self.model.predict_proba(text_vector)[0]
            classes = self.model.classes_

            scores = {}
            for cls, prob in zip(classes, probabilities):
                scores[cls.lower()] = round(float(prob) * 100, 2)

            confidence = round(float(max(probabilities)) * 100, 2)
        except AttributeError:
            confidence = 85.0
            scores = self._default_scores(prediction)

        sentiment = self._normalize_sentiment(prediction)

        return {
            'sentiment': sentiment,
            'confidence': confidence,
            'positive_score': scores.get('positive', 0),
            'negative_score': scores.get('negative', 0),
            'neutral_score': scores.get('neutral', 0),
            'method': 'Machine Learning (TF-IDF + Classifier)',
            'cleaned_text': cleaned_text
        }

    def analyze_with_textblob(self, text):
        """
        Analyze sentiment using TextBlob (fallback method)

        Args:
            text (str): Input text

        Returns:
            dict: Sentiment results
        """
        cleaned_text = self.preprocessor.preprocess(text)

        if not cleaned_text:
            return self._empty_result()

        blob = TextBlob(text)
        polarity = blob.sentiment.polarity  # -1 to 1
        subjectivity = blob.sentiment.subjectivity  # 0 to 1

        # Determine sentiment
        if polarity > 0.1:
            sentiment = 'Positive'
        elif polarity < -0.1:
            sentiment = 'Negative'
        else:
            sentiment = 'Neutral'

        # Calculate scores
        positive_score = max(0, polarity) * 100
        negative_score = max(0, -polarity) * 100
        neutral_score = max(0, (1 - abs(polarity))) * 50

        # Normalize scores to sum to 100
        total = positive_score + negative_score + neutral_score
        if total > 0:
            positive_score = round((positive_score / total) * 100, 2)
            negative_score = round((negative_score / total) * 100, 2)
            neutral_score = round((neutral_score / total) * 100, 2)
        else:
            positive_score = 0
            negative_score = 0
            neutral_score = 100

        confidence = round(abs(polarity) * 100, 2)
        if confidence < 30:
            confidence = 30 + confidence  # minimum confidence

        return {
            'sentiment': sentiment,
            'confidence': min(confidence, 99.0),
            'positive_score': positive_score,
            'negative_score': negative_score,
            'neutral_score': neutral_score,
            'polarity': round(polarity, 4),
            'subjectivity': round(subjectivity, 4),
            'method': 'TextBlob (Rule-Based)',
            'cleaned_text': cleaned_text
        }

    def analyze(self, text):
        """
        Main analysis method - uses ML model if available, else TextBlob

        Args:
            text (str): Input text

        Returns:
            dict: Complete sentiment analysis results
        """
        if not text or not text.strip():
            return self._empty_result()

        if self.model_loaded:
            result = self.analyze_with_ml(text)
        else:
            result = self.analyze_with_textblob(text)

        result['original_text'] = text
        result['word_count'] = len(text.split())
        result['char_count'] = len(text)

        return result

    def _normalize_sentiment(self, prediction):
        """Normalize sentiment label"""
        prediction = str(prediction).strip().lower()
        if prediction in ['positive', 'pos', '1', 'p']:
            return 'Positive'
        elif prediction in ['negative', 'neg', '0', 'n', '-1']:
            return 'Negative'
        else:
            return 'Neutral'

    def _default_scores(self, prediction):
        """Generate default scores when probabilities unavailable"""
        sentiment = self._normalize_sentiment(prediction)
        if sentiment == 'Positive':
            return {'positive': 75, 'negative': 10, 'neutral': 15}
        elif sentiment == 'Negative':
            return {'positive': 10, 'negative': 75, 'neutral': 15}
        else:
            return {'positive': 20, 'negative': 20, 'neutral': 60}

    def _empty_result(self):
        """Return empty/default result"""
        return {
            'sentiment': 'Neutral',
            'confidence': 0,
            'positive_score': 0,
            'negative_score': 0,
            'neutral_score': 100,
            'method': 'N/A',
            'cleaned_text': '',
            'original_text': '',
            'word_count': 0,
            'char_count': 0,
            'error': 'No valid text provided'
        }