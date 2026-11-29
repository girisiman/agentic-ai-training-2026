"""
Document loaders for PDF, TXT, and DOCX.
"""
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader, Docx2txtLoader
from langchain_core.documents import Document


def load_documents(file_paths: List[Path]) -> List[Document]:
    """Load documents from a list of file paths (PDF, TXT, DOCX)."""
    docs = []
    for path in file_paths:
        path = Path(path)
        suffix = path.suffix.lower()
        try:
            if suffix == ".pdf":
                loader = PyPDFLoader(str(path))
            elif suffix == ".txt":
                loader = TextLoader(str(path), encoding="utf-8")
            elif suffix == ".docx":
                loader = Docx2txtLoader(str(path))
            else:
                continue
            loaded = loader.load()
            for d in loaded:
                d.metadata["source"] = path.name
            docs.extend(loaded)
        except Exception as e:
            print(f"Failed to load {path}: {e}")
    return docs