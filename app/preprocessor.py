import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer, PorterStemmer

# Download required NLTK data
nltk_packages = ['punkt', 'stopwords', 'wordnet', 'punkt_tab']
for package in nltk_packages:
    try:
        nltk.download(package, quiet=True)
    except Exception:
        pass


class TextPreprocessor:
    """
    Text Preprocessing Module
    Cleans and normalizes raw text for sentiment analysis
    """

    def __init__(self):
        try:
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
            nltk.download('stopwords', quiet=True)
            self.stop_words = set(stopwords.words('english'))

        self.lemmatizer = WordNetLemmatizer()
        self.stemmer = PorterStemmer()

        # Keep sentiment-important words
        self.keep_words = {
            'not', 'no', 'never', 'neither', 'nobody', 'nothing',
            'nowhere', 'nor', 'cannot', 'without', 'but', 'however',
            'very', 'most', 'more', 'much', 'really', 'too',
            'good', 'bad', 'great', 'terrible', 'excellent', 'worst',
            'best', 'love', 'hate', 'like', 'dislike', 'amazing',
            'horrible', 'wonderful', 'awful', 'fantastic', 'poor'
        }

        # Remove these from stop words to keep sentiment info
        self.stop_words -= self.keep_words

    def to_lowercase(self, text):
        """Convert text to lowercase"""
        return text.lower()

    def remove_urls(self, text):
        """Remove URLs from text"""
        url_pattern = re.compile(r'https?://\S+|www\.\S+')
        return url_pattern.sub('', text)

    def remove_html_tags(self, text):
        """Remove HTML tags"""
        html_pattern = re.compile(r'<.*?>')
        return html_pattern.sub('', text)

    def remove_special_characters(self, text):
        """Remove special characters and numbers"""
        # Keep only letters and spaces
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        return text

    def remove_extra_whitespace(self, text):
        """Remove extra whitespace"""
        return ' '.join(text.split())

    def tokenize(self, text):
        """Tokenize text into words"""
        try:
            return word_tokenize(text)
        except LookupError:
            nltk.download('punkt', quiet=True)
            nltk.download('punkt_tab', quiet=True)
            return word_tokenize(text)

    def remove_stopwords(self, tokens):
        """Remove stop words from token list"""
        return [token for token in tokens if token not in self.stop_words]

    def lemmatize(self, tokens):
        """Apply lemmatization to tokens"""
        return [self.lemmatizer.lemmatize(token) for token in tokens]

    def stem(self, tokens):
        """Apply stemming to tokens"""
        return [self.stemmer.stem(token) for token in tokens]

    def preprocess(self, text, use_lemmatization=True):
        """
        Complete preprocessing pipeline

        Args:
            text (str): Raw input text
            use_lemmatization (bool): Use lemmatization if True, stemming if False

        Returns:
            str: Cleaned and preprocessed text
        """
        if not text or not isinstance(text, str):
            return ""

        # Step 1: Lowercase
        text = self.to_lowercase(text)

        # Step 2: Remove URLs
        text = self.remove_urls(text)

        # Step 3: Remove HTML tags
        text = self.remove_html_tags(text)

        # Step 4: Remove special characters
        text = self.remove_special_characters(text)

        # Step 5: Remove extra whitespace
        text = self.remove_extra_whitespace(text)

        # Step 6: Tokenize
        tokens = self.tokenize(text)

        # Step 7: Remove stop words
        tokens = self.remove_stopwords(tokens)

        # Step 8: Lemmatization or Stemming
        if use_lemmatization:
            tokens = self.lemmatize(tokens)
        else:
            tokens = self.stem(tokens)

        # Step 9: Join tokens back
        cleaned_text = ' '.join(tokens)

        return cleaned_text

    def get_preprocessing_steps(self, text):
        """
        Returns each preprocessing step result for visualization

        Args:
            text (str): Raw input text

        Returns:
            dict: Results at each step
        """
        steps = {}
        steps['original'] = text

        text_lower = self.to_lowercase(text)
        steps['lowercase'] = text_lower

        text_no_url = self.remove_urls(text_lower)
        steps['urls_removed'] = text_no_url

        text_no_html = self.remove_html_tags(text_no_url)
        steps['html_removed'] = text_no_html

        text_clean = self.remove_special_characters(text_no_html)
        steps['special_chars_removed'] = text_clean

        text_trimmed = self.remove_extra_whitespace(text_clean)
        steps['whitespace_removed'] = text_trimmed

        tokens = self.tokenize(text_trimmed)
        steps['tokenized'] = tokens

        tokens_no_stop = self.remove_stopwords(tokens)
        steps['stopwords_removed'] = tokens_no_stop

        tokens_lemma = self.lemmatize(tokens_no_stop)
        steps['lemmatized'] = tokens_lemma

        final = ' '.join(tokens_lemma)
        steps['final'] = final

        return steps