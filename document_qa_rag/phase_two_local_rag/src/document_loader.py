"""
Document loaders for mixed formats: PDF, TXT, DOCX.
"""
from pathlib import Path
from typing import List

from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
)
from langchain_core.documents import Document


def load_documents(file_paths: List[str | Path]) -> List[Document]:
    """Load documents from a list of file paths supporting PDF, TXT, DOCX."""
    docs: List[Document] = []
    for path in file_paths:
        path = Path(path)
        suffix = path.suffix.lower()
        try:
            if suffix == ".pdf":
                loader = PyPDFLoader(str(path))
            elif suffix == ".txt":
                loader = TextLoader(str(path), encoding="utf-8")
            elif suffix in (".docx", ".doc"):
                loader = Docx2txtLoader(str(path))
            else:
                print(f"Skipping unsupported file: {path}")
                continue
            loaded = loader.load()
            # Add source metadata
            for doc in loaded:
                doc.metadata["source"] = str(path.name)
            docs.extend(loaded)
        except Exception as e:
            print(f"Error loading {path}: {e}")
    return docs