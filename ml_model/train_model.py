"""
Sentiment Analysis - Model Training Script
Trains a Machine Learning model for sentiment classification
"""

import os
import sys
import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import classification_report, accuracy_score

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.preprocessor import TextPreprocessor


def create_sample_dataset():
    """Create a sample training dataset if no dataset file exists"""

    data = {
        'text': [
            # Positive reviews
            "This product is absolutely amazing and I love it",
            "Excellent quality and fast delivery highly recommended",
            "Best purchase I have ever made very happy",
            "The service was outstanding and the staff was very friendly",
            "I am very satisfied with this product great value for money",
            "Wonderful experience will definitely buy again",
            "This is exactly what I was looking for perfect",
            "Great product excellent build quality and design",
            "Amazing customer service they resolved my issue quickly",
            "Love this product it exceeded my expectations",
            "Fantastic quality and reasonable price very impressed",
            "The food was delicious and the ambiance was perfect",
            "Highly recommend this to everyone great experience",
            "Very good product works exactly as described",
            "Outstanding performance and reliability love it",
            "This movie was incredible very well directed",
            "Beautiful design and comfortable to use",
            "The hotel was clean comfortable and welcoming",
            "Great app very user friendly and helpful",
            "I am thrilled with this purchase thank you so much",
            "Superb quality nothing to complain about",
            "The best product in its category hands down",
            "Very impressed with the speed and accuracy",
            "Lovely experience from start to finish",
            "This is a game changer absolutely brilliant",

            # Negative reviews
            "This product is terrible and a waste of money",
            "Very disappointed with the quality it broke after one day",
            "Worst experience ever will never buy from them again",
            "The service was horrible and the staff was rude",
            "I am very unhappy with this purchase poor quality",
            "Awful product does not work as advertised",
            "Terrible customer service they never responded to my complaint",
            "This is the worst product I have ever bought",
            "Very bad quality and overpriced not worth it",
            "Extremely disappointed the product arrived damaged",
            "Horrible experience the delivery was delayed by weeks",
            "This movie was boring and a complete waste of time",
            "The food was cold and tasteless very bad restaurant",
            "I regret buying this product total disappointment",
            "Poor quality materials and bad craftsmanship",
            "The hotel was dirty and the room smelled bad",
            "Disgusting service I want my money back",
            "This app is full of bugs and crashes constantly",
            "Very frustrating experience nothing worked properly",
            "Absolutely terrible would give zero stars if possible",
            "The worst investment I have ever made",
            "Pathetic quality and misleading product description",
            "Hate this product it is completely useless",
            "Dreadful experience never coming back",
            "This is garbage pure trash not recommended at all",

            # Neutral reviews
            "The product is okay nothing special",
            "It works as expected nothing more nothing less",
            "Average quality average price",
            "Delivery was on time product is standard",
            "The service was neither good nor bad just average",
            "I have no strong feelings about this product",
            "It is a normal product does what it says",
            "The experience was fine not great not terrible",
            "Standard quality for the price range",
            "It is just an ordinary product nothing to highlight",
            "The movie was average could have been better",
            "The food was okay not the best but not bad either",
            "Regular product with regular features",
            "Neither impressed nor disappointed with this",
            "The hotel was adequate for the price",
            "This is a basic product that serves its purpose",
            "Normal experience nothing unusual happened",
            "It meets the minimum requirements",
            "An average app with standard features",
            "The product arrived as described no surprises",
            "It is acceptable but there is room for improvement",
            "Typical product for this brand",
            "The quality is moderate neither good nor bad",
            "Just an ordinary purchase nothing noteworthy",
            "The service was standard as expected",
        ],
        'sentiment': (
            ['positive'] * 25 +
            ['negative'] * 25 +
            ['neutral'] * 25
        )
    }

    return pd.DataFrame(data)


def train_model():
    """Train and save the sentiment analysis model"""

    print("=" * 60)
    print("SENTIMENT ANALYSIS - MODEL TRAINING")
    print("=" * 60)

    # Step 1: Load or create dataset
    data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
    os.makedirs(data_dir, exist_ok=True)

    dataset_path = os.path.join(data_dir, 'sentiment_dataset.csv')

    if os.path.exists(dataset_path):
        print(f"\n📁 Loading dataset from: {dataset_path}")
        df = pd.read_csv(dataset_path)
        print(f"   Dataset size: {len(df)} records")
    else:
        print("\n📝 Creating sample training dataset...")
        df = create_sample_dataset()
        df.to_csv(dataset_path, index=False)
        print(f"   Sample dataset saved to: {dataset_path}")
        print(f"   Dataset size: {len(df)} records")

    # Show class distribution
    print(f"\n📊 Class Distribution:")
    print(df['sentiment'].value_counts().to_string())

    # Step 2: Preprocess text
    print("\n🔧 Preprocessing text data...")
    preprocessor = TextPreprocessor()
    df['cleaned_text'] = df['text'].apply(preprocessor.preprocess)

    # Remove empty rows after preprocessing
    df = df[df['cleaned_text'].str.strip() != '']
    print(f"   After preprocessing: {len(df)} records")

    # Step 3: Feature Extraction (TF-IDF)
    print("\n📐 Extracting features using TF-IDF...")
    vectorizer = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95
    )

    X = vectorizer.fit_transform(df['cleaned_text'])
    y = df['sentiment']

    print(f"   Feature matrix shape: {X.shape}")
    print(f"   Vocabulary size: {len(vectorizer.vocabulary_)}")

    # Step 4: Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n📂 Train/Test Split:")
    print(f"   Training samples: {X_train.shape[0]}")
    print(f"   Testing samples: {X_test.shape[0]}")

    # Step 5: Train multiple models and pick the best
    models = {
        'Logistic Regression': LogisticRegression(
            max_iter=1000, random_state=42, C=1.0
        ),
        'Naive Bayes': MultinomialNB(alpha=0.1),
        'Linear SVM': LinearSVC(max_iter=1000, random_state=42),
    }

    best_model = None
    best_model_name = ""
    best_accuracy = 0

    print("\n🤖 Training Models...")
    print("-" * 50)

    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)

        print(f"\n📌 {name}")
        print(f"   Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
        print(f"\n{classification_report(y_test, y_pred)}")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            best_model = model
            best_model_name = name

    print("=" * 50)
    print(f"\n🏆 Best Model: {best_model_name}")
    print(f"   Accuracy: {best_accuracy:.4f} ({best_accuracy * 100:.2f}%)")

    # Step 6: Save model and vectorizer
    model_dir = os.path.dirname(__file__)

    model_path = os.path.join(model_dir, 'sentiment_model.pkl')
    vectorizer_path = os.path.join(model_dir, 'tfidf_vectorizer.pkl')

    joblib.dump(best_model, model_path)
    joblib.dump(vectorizer, vectorizer_path)

    print(f"\n💾 Model saved to: {model_path}")
    print(f"💾 Vectorizer saved to: {vectorizer_path}")

    # Step 7: Quick test
    print("\n🧪 Quick Test:")
    test_texts = [
        "This is an amazing product I love it",
        "Terrible experience very disappointed",
        "The product is okay nothing special",
    ]

    for text in test_texts:
        cleaned = preprocessor.preprocess(text)
        vector = vectorizer.transform([cleaned])

        if hasattr(best_model, 'predict_proba'):
            prediction = best_model.predict(vector)[0]
            proba = best_model.predict_proba(vector)[0]
            confidence = max(proba) * 100
            print(f'   "{text}"')
            print(f'   → Sentiment: {prediction.upper()} '
                  f'(Confidence: {confidence:.1f}%)\n')
        else:
            prediction = best_model.predict(vector)[0]
            print(f'   "{text}"')
            print(f'   → Sentiment: {prediction.upper()}\n')

    print("=" * 60)
    print("✅ Model training completed successfully!")
    print("=" * 60)


if __name__ == '__main__':
    train_model()