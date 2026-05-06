"""
Tests for Sentiment Analyzer
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.sentiment_analyzer import SentimentAnalyzer


def test_analyzer():
    """Run sentiment analysis tests"""
    analyzer = SentimentAnalyzer()

    print("=" * 50)
    print("TESTING SENTIMENT ANALYZER")
    print("=" * 50)

    test_texts = [
        ("This product is absolutely amazing and wonderful!", "Positive"),
        ("Terrible quality, worst product ever bought.", "Negative"),
        ("The product is okay, nothing special.", "Neutral"),
        ("I love this phone, best purchase ever!", "Positive"),
        ("Very disappointed, waste of money.", "Negative"),
        ("It arrived on time, standard packaging.", "Neutral"),
    ]

    correct = 0
    total = len(test_texts)

    for text, expected in test_texts:
        result = analyzer.analyze(text)
        actual = result['sentiment']
        match = "✅" if actual == expected else "❌"

        if actual == expected:
            correct += 1

        print(f"\n{match} Text: '{text}'")
        print(f"   Expected: {expected} | Got: {actual}")
        print(f"   Confidence: {result['confidence']}%")
        print(f"   Method: {result['method']}")

    print(f"\n{'=' * 50}")
    print(f"Results: {correct}/{total} correct ({correct / total * 100:.1f}%)")
    print(f"{'=' * 50}")


if __name__ == '__main__':
    test_analyzer()