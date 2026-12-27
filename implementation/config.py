import os
from pathlib import Path

from dotenv import load_dotenv

from implementation.embeddings import JinaEmbeddings

load_dotenv(override=True)

ROOT = Path(__file__).resolve().parent.parent
DB_NAME = str(ROOT / "vector_db")
KNOWLEDGE_BASE = ROOT / "knowledge-base"
MODEL = "gemini-3.5-flash-lite"


def get_embeddings():
    return JinaEmbeddings(api_key=os.getenv("JINA_API_KEY"))