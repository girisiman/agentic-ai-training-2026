"""
Streamlit app for Document Q&A over mixed documents (PDF, TXT, DOCX).
Phase 2: Local RAG with Ollama.
"""
import os
import tempfile
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from src.document_loader import load_documents
from src.rag_pipeline import (
    build_vectorstore,
    create_rag_chain,
    load_vectorstore,
)

load_dotenv()

st.set_page_config(page_title="Document Q&A", page_icon="📚", layout="wide")

st.title("📚 Document Question Answering")
st.caption("Phase 2: Local RAG with Ollama | Supports PDF, TXT, DOCX")

# Sidebar for upload and settings
with st.sidebar:
    st.header("Documents")
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["pdf", "txt", "docx"],
        accept_multiple_files=True,
    )
    process_btn = st.button("Process & Index Documents", type="primary")

    st.divider()
    st.header("Settings")
    persist_dir = st.text_input("Vector store path", value="./chroma_db")
    if st.button("Load existing index"):
        st.session_state.vectorstore = load_vectorstore(persist_dir)
        if st.session_state.vectorstore:
            st.success("Index loaded")
        else:
            st.warning("No existing index found")

# Session state
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "chain" not in st.session_state:
    st.session_state.chain = None

if process_btn and uploaded_files:
    with st.spinner("Loading and indexing documents..."):
        temp_paths = []
        with tempfile.TemporaryDirectory() as tmpdir:
            for uf in uploaded_files:
                tmp_path = Path(tmpdir) / uf.name
                tmp_path.write_bytes(uf.getvalue())
                temp_paths.append(tmp_path)

            docs = load_documents(temp_paths)
            if not docs:
                st.error("No documents could be loaded.")
            else:
                st.session_state.vectorstore = build_vectorstore(docs, persist_dir)
                st.session_state.chain = create_rag_chain(st.session_state.vectorstore)
                st.success(f"Indexed {len(docs)} document(s). Ready for questions!")

# Chat interface
if st.session_state.chain is None and st.session_state.vectorstore is not None:
    st.session_state.chain = create_rag_chain(st.session_state.vectorstore)

if st.session_state.chain:
    st.subheader("Ask a question")
    question = st.text_input("Your question about the documents:")
    if st.button("Get Answer") and question:
        with st.spinner("Retrieving and generating answer..."):
            try:
                # === TEMPORARY DEBUG START ===
                retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 4})
                docs = retriever.invoke(question)
                st.write("### Retrieved chunks")
                for i, doc in enumerate(docs):
                    st.write(f"**Chunk {i+1}** (source: {doc.metadata.get('source')})")
                    st.write(doc.page_content[:800] + "...")
                    st.write("---")
                # === TEMPORARY DEBUG END ===

                response = st.session_state.chain.invoke({"question": question})
                answer = response.content if hasattr(response, "content") else str(response)
                st.markdown("### Answer")
                st.write(answer)
            except Exception as e:
                st.error(f"Error: {e}")
else:
    st.info("Upload and process documents to start asking questions.")

st.sidebar.markdown("---")
st.sidebar.caption("Modern Agentic AI Project | Phase 2 Local RAG")