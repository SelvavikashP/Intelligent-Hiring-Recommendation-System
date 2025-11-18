"""
Intelligent Hiring Recommendation System
Main Streamlit application for resume analysis and job role recommendations.
"""

import streamlit as st
import os
import sys
from pathlib import Path

# Add utils to path
sys.path.insert(0, str(Path(__file__).parent))

from utils.preprocessor import preprocess_text_to_string
from utils.skills_extractor import extract_skills
from utils.embedder import get_embedder
from utils.recommender import get_recommendations, load_job_roles
from utils.database import get_database

# Page configuration
st.set_page_config(
    page_title="Intelligent Hiring Recommendation System",
    page_icon="💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .skill-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        margin: 0.25rem;
        background-color: #e3f2fd;
        border-radius: 0.5rem;
        font-size: 0.9rem;
    }
    .recommendation-card {
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 0.5rem;
        background-color: #f5f5f5;
    }
    </style>
""", unsafe_allow_html=True)


def main():
    """Main application function."""
    
    # Header
    st.markdown('<h1 class="main-header">💼 Intelligent Hiring Recommendation System</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("---")
    
    # Sidebar
    with st.sidebar:
        st.header("📋 Instructions")
        st.markdown("""
        1. **Upload a resume** text file (.txt) or paste resume content
        2. The system will:
           - Extract technical skills
           - Analyze resume content
           - Recommend top 3 job roles
        3. View recommendations with confidence scores
        """)
        
        st.markdown("---")
        st.markdown("### ℹ️ About")
        st.markdown("""
        This system uses:
        - **NLP preprocessing** for text analysis
        - **ONNX model** for intelligent predictions
        - **Skill extraction** for technical assessment
        """)
    
    # Main content area
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📄 Resume Input")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Upload Resume (TXT file)",
            type=['txt'],
            help="Upload a text file containing the resume content"
        )
        
        # Text area for pasting
        resume_text = st.text_area(
            "Or paste resume content here:",
            height=300,
            placeholder="Paste your resume content here...\n\nExample:\nJohn Doe\nSoftware Engineer\n\nSkills: Python, Java, Machine Learning, SQL...\n\nExperience:\n..."
        )
        
        # Process button
        process_button = st.button("🚀 Analyze Resume", type="primary", use_container_width=True)
    
    with col2:
        st.subheader("📊 Results")
        
        if process_button or uploaded_file:
            # Get resume text
            if uploaded_file is not None:
                resume_text = uploaded_file.read().decode('utf-8')
                st.success(f"✅ File uploaded: {uploaded_file.name}")
            
            if resume_text and resume_text.strip():
                # Process resume
                with st.spinner("🔄 Processing resume..."):
                    try:
                        # Preprocess text
                        preprocessed_text = preprocess_text_to_string(resume_text)
                        
                        # Extract skills
                        skills = extract_skills(resume_text)
                        
                        # Get predictions
                        embedder = get_embedder()
                        
                        # Debug: Show model path (only in development)
                        import os
                        model_path = os.path.abspath(embedder.model_path)
                        if not os.path.exists(model_path):
                            st.info(f"🔍 Looking for model at: `{model_path}`")
                        
                        predictions, model_loaded = embedder.predict(resume_text)
                        
                        # Get recommendations
                        job_roles = load_job_roles()
                        recommendations = get_recommendations(
                            predictions,
                            job_roles,
                            top_k=3
                        )
                        
                        # Display results
                        st.success("✅ Analysis complete!")
                        
                        # Model status
                        if not model_loaded:
                            st.warning("⚠️ ONNX model not found. Using dummy predictions. Please place model.onnx in the models/ directory.")
                        
                        # Display extracted skills
                        st.markdown("### 🔧 Extracted Skills")
                        if skills:
                            skills_html = " ".join([
                                f'<span class="skill-badge">{skill}</span>' 
                                for skill in skills
                            ])
                            st.markdown(skills_html, unsafe_allow_html=True)
                            st.caption(f"Found {len(skills)} skills")
                        else:
                            st.info("No skills detected. Try including more technical keywords in your resume.")
                        
                        # Display recommendations
                        st.markdown("### 🎯 Top 3 Job Role Recommendations")
                        
                        if recommendations:
                            for i, rec in enumerate(recommendations, 1):
                                confidence = rec['confidence']
                                confidence_pct = confidence * 100
                                
                                # Recommendation card
                                with st.container():
                                    st.markdown(f"#### {i}. {rec['role']}")
                                    
                                    # Progress bar for confidence
                                    st.progress(confidence)
                                    st.caption(f"Confidence: {confidence_pct:.2f}%")
                                    
                                    st.markdown("---")
                        else:
                            st.info("No recommendations available.")
                        
                        # Save to database (optional)
                        try:
                            db = get_database()
                            db.save_recommendation(resume_text, skills, recommendations)
                        except Exception:
                            pass  # Silently fail if database save fails
                        
                    except Exception as e:
                        st.error(f"❌ Error processing resume: {str(e)}")
                        st.exception(e)
            else:
                st.warning("⚠️ Please upload a file or paste resume content to analyze.")
        else:
            st.info("👈 Upload a resume file or paste content to get started.")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666; padding: 1rem;'>"
        "Intelligent Hiring Recommendation System | Powered by ONNX & NLP"
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()

