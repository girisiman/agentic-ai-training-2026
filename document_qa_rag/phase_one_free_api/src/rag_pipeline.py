"""
RAG pipeline: chunking, embedding (local), vector store (Chroma), retrieval + generation with free LLM API.
"""
import os
from typing import List

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()


def get_embeddings():
    model_name = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    return HuggingFaceEmbeddings(model_name=model_name)


def get_llm():
    provider = os.getenv("LLM_PROVIDER", "groq").lower()
    model = os.getenv("LLM_MODEL", "qwen/qwen3.8-27b")

    if provider == "groq":
        return ChatOpenAI(
            model=model,
            api_key=os.getenv("GROQ_API_KEY"),
            base_url="https://api.groq.com/openai/v1",
            temperature=0.1,
        )
    elif provider == "gemini":
        return ChatOpenAI(
            model=model,
            api_key=os.getenv("GOOGLE_API_KEY"),
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
            temperature=0.1,
        )
    else:
        raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")


def build_vectorstore(docs: List[Document], persist_directory: str = "./chroma_db") -> Chroma:
    """Chunk documents, embed locally, and store in Chroma."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""],
    )
    chunks = splitter.split_documents(docs)

    embeddings = get_embeddings()
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
    )
    return vectorstore


def load_vectorstore(persist_directory: str = "./chroma_db") -> Chroma | None:
    """Load existing Chroma vector store if it exists."""
    if not os.path.exists(persist_directory):
        return None
    embeddings = get_embeddings()
    return Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
    )


def create_rag_chain(vectorstore: Chroma):
    """Create a simple RAG chain for Q&A."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    llm = get_llm()

    prompt = ChatPromptTemplate.from_template(
        """You are a helpful assistant for answering questions based on the provided context.
Use only the context below to answer the question. If the answer is not in the context, say you don't know.
Cite the source document when possible.

Context:
{context}

Question: {question}

Answer:"""
    )

    def format_docs(docs):
        return "\n\n".join(
            f"[Source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}"
            for d in docs
        )

    # Correct LCEL chain
    chain = (
        {
            "context": lambda x: format_docs(retriever.invoke(x["question"])),
            "question": lambda x: x["question"],
        }
        | prompt
        | llm
    )
    return chain