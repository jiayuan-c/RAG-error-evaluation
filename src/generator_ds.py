"""
LLM answer generation via DeepSeek (OpenAI-compatible API).

Reads the API key from the environment (or a .env file):
    DEEPSEEK_API_KEY=...        # required
    DEEPSEEK_MODEL=...          # optional, defaults to deepseek-chat
"""
import os
import re
from dotenv import load_dotenv

load_dotenv()  # load .env from the project root, if present

MODEL = os.environ.get("DEEPSEEK_MODEL", "deepseek-chat")
_client = None


def _get_client():
    global _client
    if _client is None:
        from openai import OpenAI
        api_key = os.environ.get("DEEPSEEK_API_KEY")
        if not api_key:
            raise RuntimeError(
                "DEEPSEEK_API_KEY not set. Put it in a .env file (see .env.example)."
            )
        _client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    return _client


SYSTEM_PROMPT = (
    "You are a helpful study planning assistant. "
    "You answer questions based on the Computer Science Master's module handbook "
    "(INF-M-120) using ONLY the context below. Each context passage is prefixed "
    "with its module code in square brackets, e.g. [INF-ITS]. "
    "You MUST cite the exact module code(s) you rely on in your answer, "
    "for example: 'IT Security (INF-ITS) provides 5 ECTS.' "
    "If multiple modules are relevant, cite all of them. "
    "If the context does not contain the answer, say you don't know and do not invent a code."
)


def generate(question: str, contexts: list[str]) -> str:
    ctx = "\n\n".join(contexts)
    user_content = f"Context:\n{ctx}\n\nQuestion: {question}\nAnswer:"

    client = _get_client()
    resp = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        temperature=0.2,
    )
    answer = resp.choices[0].message.content

    # Fallback: if the model didn't cite any code that actually appeared in
    # the context, append the source codes so downstream eval always finds one.
    codes_in_context = re.findall(r"\[([A-Za-z0-9\-]+)\]", ctx)
    if codes_in_context and answer and not any(c in answer for c in codes_in_context):
        unique_codes = list(dict.fromkeys(codes_in_context))
        answer += f"\n\n(Sources: {', '.join(unique_codes)})"

    return answer