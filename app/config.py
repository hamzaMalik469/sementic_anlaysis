import os


class Config:
    """Application configuration"""
    SECRET_KEY = os.environ.get('SECRET_KEY') or 'sentiment-analysis-secret-key-2024'
    BASE_DIR = os.path.abspath(os.path.dirname(__file__))
    SQLALCHEMY_DATABASE_URI = 'sqlite:///' + os.path.join(
        os.path.dirname(BASE_DIR), 'database', 'sentiment.db'
    )
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    MODEL_PATH = os.path.join(os.path.dirname(BASE_DIR), 'ml_model')
    DATA_PATH = os.path.join(os.path.dirname(BASE_DIR), 'data')