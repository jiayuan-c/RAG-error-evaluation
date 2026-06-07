"""
LLM answer generation via Google Gemini.

Reads the API key from the environment (or a .env file):
    GEMINI_API_KEY=...        # required
    GEMINI_MODEL=...          # optional, defaults to gemini-2.5-flash
"""
import os
from dotenv import load_dotenv

load_dotenv()  # load .env from the project root, if present

MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
_client = None


def _get_client():
    global _client
    if _client is None:
        from google import genai
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY not set. Put it in a .env file (see .env.example)."
            )
        _client = genai.Client(api_key=api_key)
    return _client

# Answer `question` grounded ONLY in the retrieved `contexts`.
def generate(question: str, contexts: list[str]) -> str:
    ctx = "\n\n".join(contexts)
    prompt = (
        "You are a helpful study planning assistant."
        "You answer questions based on the Computer Science Master's module handbook "
        "(INF-M-120) using ONLY the context below. Cite the module codes you rely on, "
        "e.g. [P 1]. If the context does not contain the answer, say you don't know.\n\n"
        f"Context:\n{ctx}\n\n"
        f"Question: {question}\nAnswer:"
    )
    client = _get_client()
    resp = client.models.generate_content(model=MODEL, contents=prompt)
    return resp.text
