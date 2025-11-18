"""
Database utilities for the hiring recommendation system.
Minimal implementation for future database integration.
"""

from typing import Optional, Dict, List
import json
import os


class RecommendationDatabase:
    """Minimal database utility for storing recommendations."""
    
    def __init__(self, db_path: str = None):
        """
        Initialize database.
        
        Args:
            db_path (str): Path to database file (JSON-based for simplicity)
        """
        if db_path is None:
            db_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                'data', 'recommendations.json'
            )
        self.db_path = db_path
        self.data = self._load_data()
    
    def _load_data(self) -> Dict:
        """Load data from JSON file."""
        if os.path.exists(self.db_path):
            try:
                with open(self.db_path, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except Exception:
                return {'recommendations': []}
        return {'recommendations': []}
    
    def _save_data(self):
        """Save data to JSON file."""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        with open(self.db_path, 'w', encoding='utf-8') as f:
            json.dump(self.data, f, indent=2, ensure_ascii=False)
    
    def save_recommendation(
        self,
        resume_text: str,
        skills: List[str],
        recommendations: List[Dict[str, float]]
    ) -> bool:
        """
        Save a recommendation record.
        
        Args:
            resume_text (str): Resume text
            skills (List[str]): Extracted skills
            recommendations (List[Dict[str, float]]): Recommendations
            
        Returns:
            bool: Success status
        """
        try:
            record = {
                'resume_preview': resume_text[:200] + '...' if len(resume_text) > 200 else resume_text,
                'skills': skills,
                'recommendations': recommendations
            }
            self.data['recommendations'].append(record)
            self._save_data()
            return True
        except Exception:
            return False
    
    def get_recent_recommendations(self, limit: int = 10) -> List[Dict]:
        """
        Get recent recommendations.
        
        Args:
            limit (int): Maximum number of records to return
            
        Returns:
            List[Dict]: List of recommendation records
        """
        return self.data['recommendations'][-limit:]


# Global instance
_db_instance = None


def get_database() -> RecommendationDatabase:
    """Get or create global database instance."""
    global _db_instance
    if _db_instance is None:
        _db_instance = RecommendationDatabase()
    return _db_instance

