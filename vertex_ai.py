import os
import json
import re
from typing import Any, Dict, List, Optional
from dotenv import load_dotenv
from google import genai
import logging

load_dotenv()
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

PROJECT = os.getenv("VERTEX_PROJECT")
LOCATION = os.getenv("VERTEX_REGION", "us-central1")
MODEL_NAME = os.getenv("VERTEX_MODEL", "gemini-2.5-flash")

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

def _strip_code_fence(s: str) -> str:
    """Remove common fenced code blocks like ```json ... ```"""
    if not s:
        return s
    s = re.sub(r"^```(?:json|js|python|text)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s, flags=re.IGNORECASE)
    return s

def parse_json_from_model(raw_text: str) -> Dict[str, Any]:
    """
    Try to extract a single JSON object from the model output.
    - Strip code fences
    - Try direct json.loads
    - If that fails, find the first balanced { ... } block
    - If still fails, raise with helpful debug snippet
    """
    if raw_text is None:
        raise ValueError("Model returned no text")

    t = raw_text.strip()
    t = _strip_code_fence(t).strip()

    # Try direct parse
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        # Find first '{' and attempt to match braces
        start = t.find("{")
        if start == -1:
            raise ValueError(f"Model output did not contain '{{' - raw head: {t[:400]!r}")

        stack = 0
        end_idx = -1
        for i in range(start, len(t)):
            if t[i] == "{":
                stack += 1
            elif t[i] == "}":
                stack -= 1
                if stack == 0:
                    end_idx = i
                    break

        if end_idx != -1:
            candidate = t[start:end_idx+1]
            try:
                return json.loads(candidate)
            except json.JSONDecodeError:
                raise ValueError(f"Model output JSON candidate invalid. Candidate head: {candidate[:800]!r}")
        else:
            # truncated JSON (no matching closing brace)
            raise ValueError(f"Model output appears truncated or missing closing '}}'. Raw head: {t[:800]!r}")

def call_gemini_with_json(
    user_sentences: List[Dict[str, Any]],
    available_articles: Optional[List[Dict[str, Any]]] = None,
    max_output_tokens: int = 50000,
    temperature: float = 0.0
) -> Dict[str, Any]:
    """
    Build the prompt from user_sentences and available_articles, call Vertex (via google.genai),
    and return parsed JSON as python dict.
    """
    if available_articles is None:
        available_articles = []

    # Defensive: accept either "text" or legacy "sentence"
    sentences_text = "\n".join(
        [f'{i+1}) "{(s.get("text") or s.get("sentence") or "")}"' for i, s in enumerate(user_sentences)]
    )

    articles_text = ""
    if available_articles:
        parts = []
        for a in available_articles:
            parts.append(
                f'- id: {a.get("id","unknown")}\n'
                f'  title: {a.get("title","")}\n'
                f'  url: {a.get("url","")}\n'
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

    prompt = SYSTEM_PROMPT + "\n" + user_instructions

    logger.debug("Calling Vertex model=%s project=%s location=%s", MODEL_NAME, PROJECT, LOCATION)
    logger.debug("PROMPT HEAD:\n%s", prompt[:4000]) 

    client = genai.Client(vertexai=True, project=PROJECT, location=LOCATION)

    resp = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config={"temperature": temperature, "max_output_tokens": max_output_tokens},
    )

    raw_text = getattr(resp, "text", None) or str(resp)
    print("=== RAW MODEL OUTPUT ===")
    print(raw_text)
    print("========================")

    return parse_json_from_model(raw_text)


def map_words_to_sentence_boxes(full_text: str, ocr_words: List[Dict], sentences: List[Dict]) -> List[List[List[List[int]]]]:
    """
    Map OCR word bounding boxes to sentences.
    Returns a list (one element per sentence) of lists of word bboxes.
    Each bbox is [[x1,y1],[x2,y2],[x3,y3],[x4,y4]] as ints.

    Heuristic:
    - Walk the full_text left-to-right.
    - For each ocr_word, find the next occurrence of ocr_word['text'] in full_text from the current index.
    - Record the word's char start/end (start inclusive, end exclusive).
    - Then for each sentence, collect any word whose char range overlaps the sentence char range.
    """
    # defensive defaults
    if not full_text:
        return [[] for _ in sentences]

    cursor = 0
    word_char_ranges = []  
    lower_text = full_text 

    for w in ocr_words:
        wtext = w.get("text", "")
        bbox = w.get("bbox")
        if not wtext:
            continue
        idx = lower_text.find(wtext, cursor)
        if idx == -1:
            idx = lower_text.lower().find(wtext.lower(), cursor)
        if idx == -1:
            idx = lower_text.find(wtext)
        if idx == -1:
            start = cursor
            end = cursor + len(wtext)
            cursor = end
        else:
            start = idx
            end = idx + len(wtext)
            cursor = end
        word_char_ranges.append({"start": start, "end": end, "bbox": bbox, "text": wtext})

    sentence_boxes = []
    for s in sentences:
        s_start = s.get("start", 0)
        s_end = s.get("end", 0)
        boxes = []
        for wr in word_char_ranges:
            # overlap test
            if wr["end"] > s_start and wr["start"] < s_end:
                if wr.get("bbox"):
                    boxes.append(wr["bbox"])
        sentence_boxes.append(boxes)

    return sentence_boxes
