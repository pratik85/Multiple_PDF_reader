# PDF Q&A Streamlit App

This project allows you to ingest PDF files, create a searchable vector store using TF-IDF, and interact with your documents using a Streamlit-based Q&A interface. Optionally, you can use OpenAI for answer summarization.

## Features
- Ingest all PDFs in a folder and create a TF-IDF vector store
- Ask questions and get relevant answers from your documents
- Summarize answers using OpenAI (optional)
- Simple Streamlit web interface

## Setup Instructions

### 1. Clone the repository (if using git)
```
git clone <your-repo-url>
cd <your-repo-folder>
```

### 2. Create and activate a virtual environment
```
python -m venv venv
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate
```

### 3. Install dependencies
```
pip install -r Self_deep_nlp/requirements.txt
```

### 4. Ingest PDFs and create the vector store
Place your PDF files in the folder:
```
D:\ML_Dec2025\Self\PDF
```
Then run:
```
python Self_deep_nlp/Self_deep_nlp.py
```

### 5. Run the Streamlit app
```
streamlit run Self_deep_nlp/app.py
```

### 6. (Optional) Use OpenAI Summarization
- Enter your OpenAI API key in the Streamlit app when prompted.

## Troubleshooting
- If you see errors about missing packages, run `pip install -r Self_deep_nlp/requirements.txt` again.
- If you see `NotFittedError`, re-run the ingestion script.
- If you change your PDFs, re-run the ingestion script to update the vector store.

## Push to GitHub
If you want to push your project to GitHub:
```
git init
# (if not already a git repo)
git add .
git commit -m "Initial commit"
git remote add origin <your-repo-url>
git push -u origin main
```

---

Enjoy your PDF Q&A app!
