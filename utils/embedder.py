"""
Embedding and ONNX model inference utilities.
Handles TF-IDF vectorization and ONNX model prediction.
"""

import os
import numpy as np
import onnxruntime as ort
from sklearn.feature_extraction.text import TfidfVectorizer
from typing import List, Tuple
import pickle


class ResumeEmbedder:
    """Handles text embedding and ONNX model inference."""
    
    def __init__(self, model_path: str = None, max_features: int = 1000):
        """
        Initialize the embedder.
        
        Args:
            model_path (str): Path to ONNX model file
            max_features (int): Maximum features for TF-IDF vectorizer
        """
        if model_path:
            self.model_path = os.path.abspath(model_path)
        else:
            # Try multiple path resolution strategies
            base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            model_path_candidate = os.path.abspath(os.path.join(base_dir, 'models', 'model.onnx'))
            
            # If not found, try relative to current working directory
            if not os.path.exists(model_path_candidate):
                cwd_model_path = os.path.abspath(os.path.join(os.getcwd(), 'hiring_recommender', 'models', 'model.onnx'))
                if os.path.exists(cwd_model_path):
                    model_path_candidate = cwd_model_path
                else:
                    # Try relative to app.py location (if running from parent directory)
                    parent_cwd = os.path.abspath(os.path.join(os.getcwd(), 'models', 'model.onnx'))
                    if os.path.exists(parent_cwd):
                        model_path_candidate = parent_cwd
            
            self.model_path = model_path_candidate
        self.max_features = max_features
        # Initialize vectorizer with parameters that work for single documents
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            min_df=1,
            max_df=1.0,  # Changed to 1.0 to work with single documents
            stop_words='english'
        )
        self.session = None
        self.is_fitted = False
        
    def _load_model(self):
        """Load ONNX model if it exists."""
        # Convert to absolute path for better reliability
        abs_model_path = os.path.abspath(self.model_path)
        
        if os.path.exists(abs_model_path):
            try:
                self.session = ort.InferenceSession(abs_model_path)
                return True
            except Exception as e:
                # Print more detailed error for debugging
                import sys
                print(f"Warning: Could not load ONNX model from {abs_model_path}: {e}", file=sys.stderr)
                return False
        else:
            # Try to find the model in common locations
            possible_paths = [
                abs_model_path,
                os.path.join(os.path.dirname(os.path.dirname(__file__)), 'models', 'model.onnx'),
                os.path.join(os.getcwd(), 'hiring_recommender', 'models', 'model.onnx'),
                os.path.join(os.getcwd(), 'models', 'model.onnx'),
            ]
            
            for path in possible_paths:
                abs_path = os.path.abspath(path)
                if os.path.exists(abs_path):
                    try:
                        self.session = ort.InferenceSession(abs_path)
                        self.model_path = abs_path  # Update to found path
                        return True
                    except Exception as e:
                        continue
            
            return False
    
    def fit_vectorizer(self, texts: List[str]):
        """
        Fit the TF-IDF vectorizer on sample texts.
        This should be called with training data or sample resumes.
        
        Args:
            texts (List[str]): List of text samples to fit on
        """
        if texts:
            # Adjust max_df based on number of documents
            if len(texts) > 1:
                # For multiple documents, use max_df=0.95 to filter common terms
                self.vectorizer = TfidfVectorizer(
                    max_features=self.max_features,
                    ngram_range=(1, 2),
                    min_df=1,
                    max_df=0.95,
                    stop_words='english'
                )
            # For single document, max_df=1.0 is already set in initialization
            self.vectorizer.fit(texts)
            self.is_fitted = True
    
    def get_embedding(self, text: str) -> np.ndarray:
        """
        Convert text to TF-IDF embedding vector.
        
        Args:
            text (str): Input text
            
        Returns:
            np.ndarray: TF-IDF feature vector
        """
        if not self.is_fitted:
            # Fit on the input text if not already fitted
            # For single document, use parameters that work
            try:
                self.vectorizer.fit([text])
                self.is_fitted = True
            except ValueError:
                # If max_df causes issues, recreate vectorizer with safe parameters
                self.vectorizer = TfidfVectorizer(
                    max_features=self.max_features,
                    ngram_range=(1, 2),
                    min_df=1,
                    max_df=1.0,  # Safe for single document
                    stop_words='english'
                )
                self.vectorizer.fit([text])
                self.is_fitted = True
        
        # Transform text to TF-IDF vector
        vector = self.vectorizer.transform([text]).toarray()[0]
        return vector
    
    def predict(self, text: str) -> Tuple[np.ndarray, bool]:
        """
        Get predictions from ONNX model.
        
        Args:
            text (str): Input resume text
            
        Returns:
            Tuple[np.ndarray, bool]: (prediction scores, model_loaded_successfully)
        """
        # Get embedding
        embedding = self.get_embedding(text)
        
        # Load model if not loaded
        if self.session is None:
            model_loaded = self._load_model()
        else:
            model_loaded = True
        
        if not model_loaded or self.session is None:
            # Return dummy predictions if model not available
            # This allows the app to work even without the model file
            num_roles = 7  # Default to 7 job roles
            dummy_scores = np.random.rand(num_roles)
            dummy_scores = dummy_scores / dummy_scores.sum()  # Normalize
            return dummy_scores, False
        
        try:
            # Get model input name
            input_name = self.session.get_inputs()[0].name
            input_shape = self.session.get_inputs()[0].shape
            
            # Handle dimension matching
            # If model expects different size, pad or truncate
            if len(input_shape) > 1:
                expected_size = input_shape[1]
            else:
                expected_size = input_shape[0] if len(input_shape) > 0 else None
            
            # Check if size is dynamic (None, 'unk', or any non-integer)
            is_dynamic = (
                expected_size is None or 
                isinstance(expected_size, str) or 
                not isinstance(expected_size, (int, np.integer))
            )
            
            if is_dynamic:
                # Dynamic input size - use embedding as is
                model_input = embedding.reshape(1, -1).astype(np.float32)
            else:
                # Fixed input size - pad or truncate
                expected_size = int(expected_size)
                if len(embedding) < expected_size:
                    # Pad with zeros
                    padded = np.zeros(expected_size, dtype=np.float32)
                    padded[:len(embedding)] = embedding
                    model_input = padded.reshape(1, -1)
                elif len(embedding) > expected_size:
                    # Truncate
                    model_input = embedding[:expected_size].reshape(1, -1).astype(np.float32)
                else:
                    model_input = embedding.reshape(1, -1).astype(np.float32)
            
            # Run inference
            outputs = self.session.run(None, {input_name: model_input})
            
            # Get predictions (assuming first output is the scores)
            predictions = outputs[0][0]
            
            # Ensure predictions are probabilities (softmax-like)
            if predictions.min() < 0:
                # Apply softmax if not already probabilities
                exp_preds = np.exp(predictions - np.max(predictions))
                predictions = exp_preds / exp_preds.sum()
            
            return predictions, True
            
        except Exception as e:
            print(f"Error during inference: {e}")
            # Return dummy predictions on error
            num_roles = 7
            dummy_scores = np.random.rand(num_roles)
            dummy_scores = dummy_scores / dummy_scores.sum()
            return dummy_scores, False


# Global instance
_embedder_instance = None


def get_embedder() -> ResumeEmbedder:
    """Get or create global embedder instance."""
    global _embedder_instance
    if _embedder_instance is None:
        _embedder_instance = ResumeEmbedder()
    return _embedder_instance

