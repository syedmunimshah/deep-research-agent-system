from __future__ import annotations

import os
from functools import lru_cache

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from deep_research_agent.config import settings


@lru_cache(maxsize=1)
def _embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=settings.embedding_model)


def _load_corpus_documents(corpus_dir: str) -> list[Document]:
    docs: list[Document] = []
    if not os.path.isdir(corpus_dir):
        return docs
    for name in os.listdir(corpus_dir):
        if name.endswith(".txt") or name.endswith(".md"):
            path = os.path.join(corpus_dir, name)
            docs.extend(TextLoader(path, encoding="utf-8").load())
    return docs


def build_or_load_vectorstore(corpus_dir: str = "data/corpus") -> FAISS | None:
    """Build a FAISS index from local .txt/.md files, caching it to disk."""
    index_path = settings.vectorstore_dir
    embeddings = _embeddings()

    if os.path.isdir(index_path):
        return FAISS.load_local(
            index_path, embeddings, allow_dangerous_deserialization=True
        )

    documents = _load_corpus_documents(corpus_dir)
    if not documents:
        return None

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
    chunks = splitter.split_documents(documents)

    store = FAISS.from_documents(chunks, embeddings)
    os.makedirs(os.path.dirname(index_path) or ".", exist_ok=True)
    store.save_local(index_path)
    return store


def retrieve(query: str, k: int = 4) -> list[Document]:
    """Retrieve the top-k most relevant chunks from the local knowledge base."""
    store = build_or_load_vectorstore()
    if store is None:
        return []
    return store.similarity_search(query, k=k)
