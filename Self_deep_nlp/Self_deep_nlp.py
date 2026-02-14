
import openai


# --- Clean, working version below ---
import importlib
import sys
import os
import openai
import streamlit as st
from sklearn.exceptions import NotFittedError
from sklearn.feature_extraction.text import TfidfVectorizer
import fitz  # PyMuPDF
import pickle
import numpy as np
import faiss

PDF_FOLDER = "D:\ML_Dec2025\Self\PDF"
VECTOR_STORE = "vector_store.pkl"

def read_pdfs():
    texts = []
    meta = []
    for file in os.listdir(PDF_FOLDER):
        if file.endswith(".pdf"):
            doc = fitz.open(os.path.join(PDF_FOLDER, file))
            for page_num, page in enumerate(doc):
                text = page.get_text()
                if text.strip():
                    texts.append(text)
                    meta.append({"file": file, "page": page_num+1})
    return texts, meta

def chunk_text(text, size=500, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start+size])
        start += size - overlap
    return chunks

def ingest():
    texts, meta = read_pdfs()
    chunks, chunk_meta = [], []
    for text, m in zip(texts, meta):
        for chunk in chunk_text(text):
            chunks.append(chunk)
            chunk_meta.append(m)
    # Use directly imported TfidfVectorizer
    vectorizer = TfidfVectorizer(stop_words='english')
    if len(chunks) == 0:
        raise ValueError("No text chunks found to fit the vectorizer.")
    vectors = vectorizer.fit_transform(chunks)
    # Ensure the vectorizer is fitted
    if not hasattr(vectorizer, 'idf_'):
        raise RuntimeError("Vectorizer was not fitted correctly.")
    with open(VECTOR_STORE, "wb") as f:
        pickle.dump((vectorizer, vectors, chunks, chunk_meta), f)
    print("✅ TF-IDF indexing complete (using dynamic imports from requirements.txt)")

def dynamic_imports(requirements_path=None):
    if requirements_path is None:
        requirements_path = os.path.join(os.path.dirname(__file__), 'requirements.txt')
    with open(requirements_path, 'r') as f:
        for line in f:
            pkg = line.strip()
            if not pkg or pkg.startswith('#') or pkg == 'os':
                continue
            # Remove version specifiers for import
            pkg_name = pkg.split('==')[0].replace('-', '_')
            try:
                globals()[pkg_name] = importlib.import_module(pkg_name)
            except ImportError as e:
                print(f"Warning: Could not import {pkg_name}. Please ensure it is installed. Error: {e}")

def main():
    st.title("PDF Q&A App with LLM Features")
    st.write("Search, summarize, and ask follow-up questions using TF-IDF and LLMs.")

    openai_api_key = st.text_input("Enter OpenAI API Key:", type="password")
    if openai_api_key:
        openai.api_key = openai_api_key

    pkl_exists = os.path.exists(VECTOR_STORE)
    if pkl_exists:
        st.success(f"Found pickle file: {VECTOR_STORE}")
    else:
        st.warning("No pickle file found. Please ingest PDFs to create the index.")

    if st.button("Ingest PDFs"):
        ingest()
        st.success("PDFs ingested and indexed!")

    if pkl_exists or st.button("Reload Pickle File"):
        try:
            with open(VECTOR_STORE, "rb") as f:
                vectorizer, vectors, chunks, chunk_meta = pickle.load(f)
            st.header("Ask a Question (Q&A)")
            if 'chat_history' not in st.session_state:
                st.session_state['chat_history'] = []
            question = st.text_input("Enter your question:")
            if question:
                try:
                    results = vectorizer.transform([question])
                    scores = vectors.dot(results.T).toarray().ravel()
                    best_idx = scores.argmax()
                    answer = chunks[best_idx]
                    st.session_state['chat_history'].append({"role": "user", "content": question})
                    st.session_state['chat_history'].append({"role": "system", "content": answer})
                    st.subheader("Best Answer:")
                    st.write(f"File: {chunk_meta[best_idx]['file']} | Page: {chunk_meta[best_idx]['page']}")
                    st.write(answer)
                    # Summarization using OpenAI
                    if openai_api_key:
                        prompt = f"Summarize the following answer for the question '{question}':\n{answer}"
                        try:
                            response = openai.ChatCompletion.create(
                                model="gpt-3.5-turbo",
                                messages=[{"role": "user", "content": prompt}]
                            )
                            summary = response.choices[0].message.content
                            st.subheader("LLM Summary:")
                            st.write(summary)
                        except Exception as e:
                            st.error(f"LLM summarization error: {e}")
                    st.write("\n---\n")
                    st.subheader("Other Relevant Chunks:")
                    top_idx = scores.argsort()[-5:][::-1]
                    for idx in top_idx:
                        if idx == best_idx:
                            continue
                        st.write(f"File: {chunk_meta[idx]['file']} | Page: {chunk_meta[idx]['page']}")
                        st.write(chunks[idx])
                except NotFittedError:
                    st.error("The vectorizer is not fitted. Please re-run the ingestion script to create a valid vector_store.pkl.")
            # Follow-up questions
            st.header("Conversation History")
            for msg in st.session_state['chat_history']:
                if msg['role'] == 'user':
                    st.write(f"**You:** {msg['content']}")
                else:
                    st.write(f"**Answer:** {msg['content']}")
        except Exception as e:
            st.error(f"Error loading pickle file: {e}")

dynamic_imports()

if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "streamlit":
        main()
    else:
        ingest()



 # ...existing code...
