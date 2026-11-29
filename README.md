# 🤖 Modern Agentic AI Training

Practical materials for teaching and building **Retrieval-Augmented Generation (RAG)** systems — from simple pipelines to agentic applications.

Designed for training government computer engineers on modern agentic AI.

---

## 📚 What’s Inside


### 💻 Code Structure
document_qa_rag/

├── phase_one_free_api/          # Classic RAG (free LLM API)

├── phase_two_local_rag/         # Fully local with Ollama

├── phase_three_agentic_rag/     # LangGraph agent + retrieval tool

└── instructions/

├── Agentic_RAG_Project_Briefs.docx

└── Setup_Instructions.docx

### 📄 Student Materials
- **Setup Instructions** — How to set up the environment and `.env` file (works for all phases)
- **Project Briefs** — Five high-impact public-administration use cases
- **Phase code** — Working starter code for each phase that students can run and improve

---

## 🚀 The Three Phases

| Phase | Name              | LLM              | Retrieval Style     | Best For                      |
|-------|-------------------|------------------|---------------------|-------------------------------|
| **1** | Free API RAG      | Groq / Gemini    | Always retrieve     | Learning the RAG pipeline     |
| **2** | Fully Local RAG   | Ollama           | Always retrieve     | Privacy and offline use       |
| **3** | Agentic RAG       | Free API or local| Agent decides       | Smarter, tool-using assistants|

**Shared indexing pipeline** (all phases):  
`Document Loading → Chunking → Local Embeddings → Chroma Vector Store`

---

## ⚡ Quick Start

### 1. Choose a phase and go to its folder
```bash
cd document_qa_rag/phase_one_free_api
# or phase_two_local_rag
# or phase_three_agentic_rag
```
### 2. Set up the environment
```bash
python -m venv .venv
# Windows:  .\.venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```
### 3. Configure the API key (Phase 1 and Phase 3)
```bash
python -m venv .venv
cp .env.example .env
# Edit .env and add your free GROQ_API_KEY or GOOGLE_API_KEY
# Phase 2 uses Ollama instead of an API key.
```
### 4 Run the app
```bash
streamlit run app.py

# 👉 Detailed steps are in document_qa_rag/instructions_documents/Setup_Instructions.docx
```
# 🛠️ Tech Stack
- Framework: LangChain (Phase 1 & 2) · LangChain + LangGraph (Phase 3)
- Embeddings: sentence-transformers (local, all phases)
- Vector Store: Chroma (all phases)
- LLM: Free API (Groq or Gemini) or Ollama
- UI: Streamlit

# 📝 License
This project is provided for educational purposes.

You are free to use, modify, and share the materials for teaching and learning.