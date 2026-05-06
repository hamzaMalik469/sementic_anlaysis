"""
Model utility functions
"""

import os
import joblib


def get_model_info():
    """Get information about the trained model"""
    model_dir = os.path.dirname(__file__)
    model_path = os.path.join(model_dir, 'sentiment_model.pkl')
    vectorizer_path = os.path.join(model_dir, 'tfidf_vectorizer.pkl')

    info = {
        'model_exists': os.path.exists(model_path),
        'vectorizer_exists': os.path.exists(vectorizer_path),
        'model_path': model_path,
        'vectorizer_path': vectorizer_path,
    }

    if info['model_exists']:
        model = joblib.load(model_path)
        info['model_type'] = type(model).__name__

        if hasattr(model, 'classes_'):
            info['classes'] = list(model.classes_)

    if info['vectorizer_exists']:
        vectorizer = joblib.load(vectorizer_path)
        info['vocabulary_size'] = len(vectorizer.vocabulary_)

    return info


if __name__ == '__main__':
    info = get_model_info()
    for key, value in info.items():
        print(f"{key}: {value}")