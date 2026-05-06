"""
Tests for Text Preprocessor
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.preprocessor import TextPreprocessor


def test_preprocessor():
    """Run preprocessing tests"""
    preprocessor = TextPreprocessor()

    print("=" * 50)
    print("TESTING TEXT PREPROCESSOR")
    print("=" * 50)

    test_cases = [
        "This is an AMAZING product! I love it!!!",
        "The worst experience ever... Very disappointed.",
        "It's okay, nothing special. Just average.",
        "Check out https://example.com for more info!",
        "<p>HTML content here</p>",
        "   Extra   spaces   everywhere   ",
        "",
        "I can't believe how good this is!!!",
        "Product #123 costs $49.99 and has 5 stars",
    ]

    for i, text in enumerate(test_cases, 1):
        result = preprocessor.preprocess(text)
        print(f"\nTest {i}:")
        print(f"  Input:  '{text}'")
        print(f"  Output: '{result}'")

    print("\n" + "=" * 50)
    print("✅ All preprocessing tests completed!")
    print("=" * 50)


if __name__ == '__main__':
    test_preprocessor()