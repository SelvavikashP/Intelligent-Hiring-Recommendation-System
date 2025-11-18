# Intelligent Hiring Recommendation System

A complete system for recommending job roles based on resume content using Deep Neural Networks (DNN) and ONNX runtime.

## Features

- 📄 Resume text processing and analysis
- 🔧 Automatic skill extraction from resumes
- 🤖 ONNX model inference for intelligent predictions
- 🎯 Top-3 job role recommendations with confidence scores
- 💻 Clean and intuitive Streamlit web interface

## Project Structure

```
hiring_recommender/
│── app.py                 # Main Streamlit application
│── requirements.txt       # Python dependencies
│── models/
│     └── model.onnx      # ONNX model file (user provides)
│── utils/
│     ├── preprocessor.py      # Text preprocessing
│     ├── skills_extractor.py  # Skill extraction
│     ├── embedder.py          # TF-IDF & ONNX inference
│     ├── recommender.py       # Recommendation logic
│     └── database.py          # Database utilities
│── data/
│     └── job_roles.csv    # Job roles dataset
│── assets/                # Icons and templates
```

## Installation

1. **Clone or navigate to the project directory:**
   ```bash
   cd hiring_recommender
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download NLTK data (if not already downloaded):**
   ```bash
   python download_nltk_data.py
   ```
   
   Or manually:
   ```python
   python -c "import nltk; nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet')"
   ```
   
   **Note:** Newer versions of NLTK require `punkt_tab` instead of `punkt`. The helper script handles this automatically.

4. **Place your ONNX model:**
   - Place your pre-trained `model.onnx` file in the `models/` directory
   - The model should accept a feature vector input and output scores for 7 job roles

## Usage

### Running the Application

```bash
streamlit run app.py
```

The application will open in your default web browser at `http://localhost:8501`

### Using the System

1. **Upload a resume:**
   - Click "Upload Resume" and select a `.txt` file, OR
   - Paste resume content directly into the text area

2. **Analyze:**
   - Click the "🚀 Analyze Resume" button
   - The system will:
     - Extract technical skills
     - Process the text
     - Run ONNX model inference
     - Generate top-3 job recommendations

3. **View Results:**
   - See extracted skills displayed as badges
   - View top-3 job role recommendations with confidence scores
   - Confidence is shown as progress bars

## Model Requirements

The ONNX model (`model.onnx`) should:

- Accept a feature vector as input (dimensions will be matched automatically)
- Output scores/probabilities for 7 job roles matching those in `data/job_roles.csv`:
  1. Data Scientist
  2. Machine Learning Engineer
  3. Backend Developer
  4. Full Stack Developer
  5. Cloud Engineer
  6. DevOps Engineer
  7. QA Automation Engineer

## Technical Details

### Text Preprocessing
- Lowercase conversion
- Stopword removal
- Lemmatization
- Token filtering

### Skill Extraction
- Rule-based dictionary matching
- Comprehensive technical skills database
- Supports 100+ common technologies and skills

### Embedding
- TF-IDF vectorization
- Automatic dimension matching with ONNX model
- Handles variable input sizes

### Recommendations
- Maps ONNX outputs to job roles
- Returns top-3 recommendations
- Includes confidence scores

## Dependencies

- `streamlit` - Web UI framework
- `onnxruntime` - ONNX model inference
- `scikit-learn` - TF-IDF vectorization
- `nltk` - Natural language processing
- `pandas` - Data handling
- `numpy` - Numerical operations

## Notes

- If the ONNX model is not found, the system will use dummy predictions for demonstration
- All paths are relative to the project root
- The system works even without the model file (with dummy predictions)

## License

This project is provided as-is for educational and demonstration purposes.

