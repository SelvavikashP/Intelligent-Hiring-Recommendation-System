"""
Text preprocessing utilities for resume processing.
Handles lowercasing, stopword removal, lemmatization, and token filtering.
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Download required NLTK data
# Handle both punkt and punkt_tab (newer NLTK versions use punkt_tab)
def _ensure_nltk_data():
    """Ensure all required NLTK data is downloaded."""
    punkt_loaded = False
    try:
        nltk.data.find('tokenizers/punkt')
        punkt_loaded = True
    except LookupError:
        try:
            nltk.data.find('tokenizers/punkt_tab')
            punkt_loaded = True
        except LookupError:
            pass
    
    if not punkt_loaded:
        # Try to download punkt_tab first (newer NLTK versions)
        try:
            nltk.download('punkt_tab', quiet=True)
        except Exception:
            try:
                # Try without quiet mode in case it needs interaction
                nltk.download('punkt_tab')
            except Exception:
                try:
                    # Fallback to old punkt
                    nltk.download('punkt', quiet=True)
                except Exception:
                    try:
                        nltk.download('punkt')
                    except Exception:
                        pass

# Download NLTK data on import
_ensure_nltk_data()

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)

try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)

# Initialize lemmatizer and stopwords
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))


def preprocess_text(text):
    """
    Preprocess resume text by:
    1. Converting to lowercase
    2. Removing special characters and keeping alphanumeric
    3. Tokenizing
    4. Removing stopwords
    5. Lemmatizing tokens
    
    Args:
        text (str): Raw resume text
        
    Returns:
        list: List of cleaned and lemmatized tokens
    """
    if not text:
        return []
    
    # Ensure NLTK data is available
    _ensure_nltk_data()
    
    # Convert to lowercase
    text = text.lower()
    
    # Remove special characters, keep alphanumeric and spaces
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    
    # Tokenize (with fallback if punkt is not available)
    try:
        tokens = word_tokenize(text)
    except LookupError as e:
        # Try to download punkt_tab if it's missing
        downloaded = False
        try:
            nltk.download('punkt_tab', quiet=True)
            downloaded = True
        except Exception:
            # Try without quiet mode (may show GUI, but needed in some cases)
            try:
                import sys
                # Redirect stdout to suppress download messages if possible
                nltk.download('punkt_tab')
                downloaded = True
            except Exception:
                pass
        
        if downloaded:
            try:
                tokens = word_tokenize(text)
            except LookupError:
                # Still failed, try punkt
                try:
                    nltk.download('punkt', quiet=True)
                    tokens = word_tokenize(text)
                except Exception:
                    tokens = text.split()
        else:
            # punkt_tab download failed, try punkt
            try:
                nltk.download('punkt', quiet=True)
                tokens = word_tokenize(text)
            except Exception:
                try:
                    nltk.download('punkt')
                    tokens = word_tokenize(text)
                except Exception:
                    # Fallback to simple whitespace tokenization
                    tokens = text.split()
    
    # Remove stopwords and lemmatize
    cleaned_tokens = []
    for token in tokens:
        if token not in stop_words and len(token) > 2:  # Filter short tokens
            lemmatized = lemmatizer.lemmatize(token)
            cleaned_tokens.append(lemmatized)
    
    return cleaned_tokens


def preprocess_text_to_string(text):
    """
    Preprocess text and return as a single string (for TF-IDF).
    
    Args:
        text (str): Raw resume text
        
    Returns:
        str: Preprocessed text as a single string
    """
    tokens = preprocess_text(text)
    return ' '.join(tokens)

