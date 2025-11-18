"""
Skill extraction utilities for identifying technical skills from resume text.
Uses rule-based dictionary matching to extract skills.
"""

import re
from typing import List, Set


# Comprehensive skill dictionary
SKILLS_DICTIONARY = {
    # Programming Languages
    'python', 'java', 'javascript', 'typescript', 'c++', 'c#', 'c', 'go', 'rust',
    'kotlin', 'swift', 'php', 'ruby', 'scala', 'r', 'matlab', 'perl', 'shell',
    'bash', 'powershell', 'sql', 'html', 'css', 'xml', 'json', 'yaml',
    
    # Web Technologies
    'react', 'angular', 'vue', 'node.js', 'express', 'django', 'flask', 'fastapi',
    'spring', 'spring boot', 'asp.net', 'laravel', 'symfony', 'rails', 'jquery',
    'bootstrap', 'tailwind', 'sass', 'less', 'webpack', 'npm', 'yarn',
    
    # Databases
    'mysql', 'postgresql', 'mongodb', 'redis', 'elasticsearch', 'cassandra',
    'oracle', 'sqlite', 'dynamodb', 'neo4j', 'couchdb', 'firebase',
    
    # Cloud & DevOps
    'aws', 'azure', 'gcp', 'google cloud', 'docker', 'kubernetes', 'k8s',
    'jenkins', 'gitlab ci', 'github actions', 'terraform', 'ansible', 'chef',
    'puppet', 'vagrant', 'nginx', 'apache', 'linux', 'unix', 'windows server',
    
    # Machine Learning & AI
    'machine learning', 'ml', 'deep learning', 'neural networks', 'tensorflow',
    'pytorch', 'keras', 'scikit-learn', 'pandas', 'numpy', 'matplotlib',
    'seaborn', 'jupyter', 'opencv', 'nltk', 'spacy', 'transformers',
    'natural language processing', 'nlp', 'computer vision', 'data science',
    
    # Data & Analytics
    'data analysis', 'data visualization', 'tableau', 'power bi', 'looker',
    'apache spark', 'hadoop', 'hive', 'pig', 'kafka', 'airflow', 'presto',
    'snowflake', 'redshift', 'bigquery',
    
    # Testing & QA
    'selenium', 'cypress', 'jest', 'pytest', 'junit', 'testng', 'mocha',
    'chai', 'jasmine', 'unit testing', 'integration testing', 'api testing',
    'automated testing', 'qa automation', 'test automation',
    
    # Version Control & Tools
    'git', 'svn', 'mercurial', 'github', 'gitlab', 'bitbucket', 'jira',
    'confluence', 'slack', 'trello', 'asana',
    
    # Mobile Development
    'android', 'ios', 'react native', 'flutter', 'xamarin', 'ionic',
    
    # Other Technologies
    'microservices', 'rest api', 'graphql', 'soap', 'grpc', 'websocket',
    'rabbitmq', 'apache kafka', 'redis', 'memcached', 'nginx', 'apache',
    'ci/cd', 'continuous integration', 'continuous deployment', 'agile', 'scrum'
}


def extract_skills(text: str) -> List[str]:
    """
    Extract technical skills from resume text using dictionary matching.
    
    Args:
        text (str): Resume text (can be raw or preprocessed)
        
    Returns:
        List[str]: List of detected skills (unique, sorted)
    """
    if not text:
        return []
    
    # Convert to lowercase for matching
    text_lower = text.lower()
    
    # Find all matching skills
    detected_skills = set()
    
    # Check for multi-word skills first (to avoid partial matches)
    for skill in sorted(SKILLS_DICTIONARY, key=len, reverse=True):
        # Use word boundaries for better matching
        pattern = r'\b' + re.escape(skill) + r'\b'
        if re.search(pattern, text_lower, re.IGNORECASE):
            detected_skills.add(skill.title())
    
    # Return sorted list of unique skills
    return sorted(list(detected_skills))


def extract_skills_from_tokens(tokens: List[str]) -> List[str]:
    """
    Extract skills from preprocessed tokens.
    
    Args:
        tokens (List[str]): List of preprocessed tokens
        
    Returns:
        List[str]: List of detected skills
    """
    if not tokens:
        return []
    
    # Join tokens back to text for matching
    text = ' '.join(tokens)
    return extract_skills(text)

