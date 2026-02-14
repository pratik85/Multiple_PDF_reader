
import streamlit as st
import os
import pickle
from sklearn.exceptions import NotFittedError

st.title("PDF Q&A App (Simple Version)")

VECTOR_STORE = "vector_store.pkl"

# Check if pickle file exists
pkl_exists = os.path.exists(VECTOR_STORE)
if pkl_exists:
    st.success(f"Found pickle file: {VECTOR_STORE}")
else:
    st.warning("No pickle file found. Please ingest PDFs to create the index.")

if pkl_exists:
    with open(VECTOR_STORE, "rb") as f:
        vectorizer, vectors, chunks, chunk_meta = pickle.load(f)
    st.header("Ask a Question (Q&A)")
    question = st.text_input("Enter your question:")
    if question:
        try:
            results = vectorizer.transform([question])
            scores = vectors.dot(results.T).toarray().ravel()
            best_idx = scores.argmax()
            st.subheader("Best Answer:")
            st.write(f"File: {chunk_meta[best_idx]['file']} | Page: {chunk_meta[best_idx]['page']}")
            st.write(chunks[best_idx])
            st.write("\n---\n")
            st.subheader("Other Relevant Chunks:")
            top_idx = scores.argsort()[-5:][::-1]
            for idx in top_idx:
                if idx == best_idx:
                    continue
                st.write(f"File: {chunk_meta[idx]['file']} | Page: {chunk_meta[idx]['page']}")
                st.write(chunks[idx])
        except NotFittedError:
            st.error("The vectorizer in your pickle file is not fitted. Please re-run your ingestion script to create a valid vector_store.pkl.")
else:
    st.info("Please run your PDF ingestion script to create the vector_store.pkl file.")
