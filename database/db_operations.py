"""
Database CRUD operations
"""

from app import db
from app.models import User, AnalysisHistory


def get_all_analyses(user_id=None, limit=50):
    """Get analysis history"""
    query = AnalysisHistory.query

    if user_id:
        query = query.filter_by(user_id=user_id)

    return query.order_by(AnalysisHistory.created_at.desc()).limit(limit).all()


def save_analysis(input_text, sentiment, confidence, user_id=None,
                  positive_score=0, negative_score=0, neutral_score=0):
    """Save a new analysis result"""
    analysis = AnalysisHistory(
        user_id=user_id,
        input_text=input_text,
        sentiment=sentiment,
        confidence=confidence,
        positive_score=positive_score,
        negative_score=negative_score,
        neutral_score=neutral_score
    )

    db.session.add(analysis)
    db.session.commit()

    return analysis


def delete_analysis(analysis_id):
    """Delete an analysis by ID"""
    analysis = AnalysisHistory.query.get(analysis_id)

    if analysis:
        db.session.delete(analysis)
        db.session.commit()
        return True

    return False


def get_statistics(user_id=None):
    """Get sentiment analysis statistics"""
    query = AnalysisHistory.query

    if user_id:
        query = query.filter_by(user_id=user_id)

    total = query.count()
    positive = query.filter_by(sentiment='Positive').count()
    negative = query.filter_by(sentiment='Negative').count()
    neutral = query.filter_by(sentiment='Neutral').count()

    return {
        'total': total,
        'positive': positive,
        'negative': negative,
        'neutral': neutral
    }