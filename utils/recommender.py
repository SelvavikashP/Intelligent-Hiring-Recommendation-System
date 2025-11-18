"""
Recommendation system utilities.
Maps ONNX model outputs to job roles and returns top recommendations.
"""

import os
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple


def load_job_roles(csv_path: str = None) -> List[str]:
    """
    Load job roles from CSV file.
    
    Args:
        csv_path (str): Path to job_roles.csv file
        
    Returns:
        List[str]: List of job role names
    """
    if csv_path is None:
        csv_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            'data', 'job_roles.csv'
        )
    
    try:
        df = pd.read_csv(csv_path)
        if 'role' in df.columns:
            return df['role'].tolist()
        else:
            # Fallback to default roles
            return get_default_job_roles()
    except Exception as e:
        print(f"Warning: Could not load job roles from CSV: {e}")
        return get_default_job_roles()


def get_default_job_roles() -> List[str]:
    """
    Get default job roles if CSV cannot be loaded.
    
    Returns:
        List[str]: Default list of job roles
    """
    return [
        'Data Scientist',
        'Machine Learning Engineer',
        'Backend Developer',
        'Full Stack Developer',
        'Cloud Engineer',
        'DevOps Engineer',
        'QA Automation Engineer'
    ]


def get_recommendations(
    prediction_scores: np.ndarray,
    job_roles: List[str] = None,
    top_k: int = 3
) -> List[Dict[str, float]]:
    """
    Get top-k job role recommendations from prediction scores.
    
    Args:
        prediction_scores (np.ndarray): Prediction scores from ONNX model
        job_roles (List[str]): List of job role names (must match scores length)
        top_k (int): Number of top recommendations to return
        
    Returns:
        List[Dict[str, float]]: List of recommendations with role and confidence
    """
    if job_roles is None:
        job_roles = load_job_roles()
    
    # Ensure arrays match
    if len(prediction_scores) != len(job_roles):
        # Truncate or pad as needed
        min_len = min(len(prediction_scores), len(job_roles))
        prediction_scores = prediction_scores[:min_len]
        job_roles = job_roles[:min_len]
    
    # Create list of (role, score) tuples
    role_scores = list(zip(job_roles, prediction_scores))
    
    # Sort by score (descending)
    role_scores.sort(key=lambda x: x[1], reverse=True)
    
    # Get top-k recommendations
    top_recommendations = role_scores[:top_k]
    
    # Format as list of dictionaries
    recommendations = [
        {
            'role': role,
            'confidence': float(score)
        }
        for role, score in top_recommendations
    ]
    
    return recommendations


def format_recommendations(recommendations: List[Dict[str, float]]) -> str:
    """
    Format recommendations as a readable string.
    
    Args:
        recommendations (List[Dict[str, float]]): List of recommendations
        
    Returns:
        str: Formatted string
    """
    if not recommendations:
        return "No recommendations available."
    
    lines = []
    for i, rec in enumerate(recommendations, 1):
        confidence_pct = rec['confidence'] * 100
        lines.append(f"{i}. {rec['role']}: {confidence_pct:.2f}%")
    
    return "\n".join(lines)

