"""
Helper script to download required NLTK data.
Run this script once before using the application:
    python download_nltk_data.py
"""

import nltk

def download_nltk_data():
    """Download all required NLTK data."""
    print("Downloading NLTK data...")
    
    # Download punkt_tab (newer versions) or punkt (older versions)
    try:
        nltk.data.find('tokenizers/punkt_tab')
        print("✓ punkt_tab already available")
    except LookupError:
        try:
            print("Downloading punkt_tab...")
            nltk.download('punkt_tab')
            print("✓ punkt_tab downloaded")
        except Exception as e:
            print(f"Could not download punkt_tab: {e}")
            try:
                print("Trying to download punkt...")
                nltk.download('punkt')
                print("✓ punkt downloaded")
            except Exception as e2:
                print(f"Could not download punkt: {e2}")
    
    # Download stopwords
    try:
        nltk.data.find('corpora/stopwords')
        print("✓ stopwords already available")
    except LookupError:
        try:
            print("Downloading stopwords...")
            nltk.download('stopwords')
            print("✓ stopwords downloaded")
        except Exception as e:
            print(f"Could not download stopwords: {e}")
    
    # Download wordnet
    try:
        nltk.data.find('corpora/wordnet')
        print("✓ wordnet already available")
    except LookupError:
        try:
            print("Downloading wordnet...")
            nltk.download('wordnet')
            print("✓ wordnet downloaded")
        except Exception as e:
            print(f"Could not download wordnet: {e}")
    
    print("\nNLTK data download complete!")

if __name__ == "__main__":
    download_nltk_data()

