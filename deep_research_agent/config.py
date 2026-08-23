import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    max_revision_cycles: int = int(os.getenv("MAX_REVISION_CYCLES", "2"))
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    vectorstore_dir: str = os.path.join("data", "vectorstore")
    memory_db_path: str = os.path.join("data", "memory.sqlite")
    max_search_results: int = 5


settings = Settings()


def get_llm(temperature: float = 0.2):
    from langchain_groq import ChatGroq

    if not settings.groq_api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Copy .env.example to .env and add your key."
        )
    return ChatGroq(
        model=settings.groq_model,
        api_key=settings.groq_api_key,
        temperature=temperature,
    )
