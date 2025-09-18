# vertex_ai.py
import json
import os
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from google import genai

# Load env vars
load_dotenv()

PROJECT = os.getenv("VERTEX_PROJECT")
LOCATION = os.getenv("VERTEX_REGION", "us-central1")
MODEL_NAME = os.getenv("VERTEX_MODEL", "gemini-1.5-flash")

SYSTEM_PROMPT = """
You are a strict, impartial fact-checking assistant. ALWAYS return exactly ONE JSON object and nothing else.
Do NOT include any plaintext commentary before or after the JSON.

The JSON must have the following top-level keys:
- score: integer between 0 and 100 (higher = more credible)
- verdict: one of "likely_true", "uncertain", "likely_false"
- explanation: short string (<= 30 words)
- manipulation_types: list of short strings (may be empty)
- note_on_missing_evidence: null or short string
- related_articles: array of objects with keys:
    id (string), title (string), url (string), snippet (string), source (string), published_at (string or null), source_trust (float 0-1 or null)
- sentence_breakdown: array of objects with keys:
    text (string), start (int), end (int), tag (boolean), reason (string), evidence_refs (array)
"""

def parse_json_from_model(raw_text: str) -> Dict[str, Any]:
    raw_text = raw_text.strip()
    try:
        return json.loads(raw_text)
    except json.JSONDecodeError:
        start = raw_text.find("{")
        end = raw_text.rfind("}")
        if start != -1 and end != -1 and end > start:
            candidate = raw_text[start:end+1]
            return json.loads(candidate)
        raise ValueError(f"Model output not valid JSON. Raw: {raw_text}")

def call_gemini_with_json(
    user_sentences: List[Dict[str, Any]],
    available_articles: Optional[List[Dict[str, Any]]] = None,
    max_output_tokens: int = 1024,
    temperature: float = 0.0
) -> Dict[str, Any]:
    if available_articles is None:
        available_articles = []

    sentences_text = "\n".join([f'{i+1}) "{s["text"]}"' for i, s in enumerate(user_sentences)])
    articles_text = ""
    if available_articles:
        parts = []
        for a in available_articles:
            parts.append(
                f'- id: {a.get("id","unknown")}\n'
                f'  title: {a.get("title")}\n'
                f'  url: {a.get("url")}\n'
                f'  snippet: {a.get("snippet","")}\n'
                f'  source: {a.get("source","")}\n'
                f'  published_at: {a.get("published_at","")}\n'
                f'  source_trust: {a.get("source_trust","")}'
            )
        articles_text = "\n\nAvailable articles:\n" + "\n".join(parts)

    user_instructions = f"""
User sentences:
{sentences_text}

{articles_text}

Task:
1) For each sentence, determine if it is supported (true) or not (false).
2) Reference article ids in evidence_refs if available.
3) Return JSON strictly following the schema in SYSTEM_PROMPT.
"""

    client = genai.Client(vertexai=True, project=PROJECT, location=LOCATION)

    resp = client.models.generate_content(
        model=MODEL_NAME,
        contents=SYSTEM_PROMPT + "\n" + user_instructions,
        config={"temperature": temperature, "max_output_tokens": max_output_tokens},
    )

    raw_text = resp.text
    print("=== RAW MODEL OUTPUT ===")
    print(raw_text)
    print("========================")

    return parse_json_from_model(raw_text)
