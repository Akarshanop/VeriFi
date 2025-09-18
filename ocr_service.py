# ocr_service.py
import io
from typing import Optional
from fastapi import APIRouter, File, UploadFile, Form, HTTPException
from PIL import Image
import pytesseract
import logging

from utils import split_sentences_with_indices
from vertex_ai import call_gemini_with_json
from model import AnalyzeResponse, Highligh, RelatedArticle

router = APIRouter()
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

def ocr_with_pytesseract(image_bytes: bytes, lang: str = "eng") -> str:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    return pytesseract.image_to_string(image, lang=lang)

@router.post("/process", response_model=AnalyzeResponse)
async def process_input(
    user_id: str = Form(...),
    lang: Optional[str] = Form("en"),
    image: Optional[UploadFile] = File(None),
    text: Optional[str] = Form(None),
):
    """
    Process either:
    - An image (screenshot) -> OCR -> analyze
    - OR plain text -> analyze
    Exactly ONE must be provided, otherwise error.
    """
    if (image is None and not text) or (image is not None and text):
        raise HTTPException(
            status_code=400,
            detail="You must provide exactly one of 'text' or 'image'."
        )

    if image:
        contents = await image.read()
        try:
            plain_text = ocr_with_pytesseract(contents, lang=("eng" if "en" in (lang or "") else "eng"))
        except Exception as e:
            logger.exception("OCR failed")
            raise HTTPException(status_code=500, detail=f"OCR failed: {e}")
    else:
        plain_text = text or ""

    sentences = split_sentences_with_indices(plain_text)
    available_articles = []
    logger.debug("Sentences parsed for user_id=%s: %s", user_id, sentences[:10])

    try:
        ai_parsed = call_gemini_with_json(user_sentences=sentences, available_articles=available_articles)
    except Exception as e:
        logger.exception("Vertex call failed")
        highlights = [
            Highligh(
                text=s.get("text", ""),
                start=s.get("start", 0),
                end=s.get("end", 0),
                tag=False,
                reason="AI error",
            )
            for s in sentences
        ]
        return AnalyzeResponse(
            score=0,
            verdict=False,
            Highlighs=highlights,
            related_articles=[],
            explanation=f"AI analysis failed: {str(e)}",
        )
    highlights = [
        Highligh(
            text=s.get("text", ""),
            start=s.get("start", 0),
            end=s.get("end", 0),
            tag=bool(s.get("tag", False)),
            reason=s.get("reason"),
        )
        for s in ai_parsed.get("sentence_breakdown", [])
    ]
    print("Highlights:", highlights)
    related_articles = [
        RelatedArticle(
            title=a.get("title", ""),
            url=a.get("url", ""),
            snippet=a.get("snippet"),
            published_at=a.get("published_at"),
            source=a.get("source"),
        )
        for a in ai_parsed.get("related_articles", [])
    ]

    return AnalyzeResponse(
        score=int(ai_parsed.get("score", 0)),
        verdict=True if ai_parsed.get("verdict") == "likely_true" else False,
        Highlighs=highlights,
        related_articles=related_articles,
        explanation=ai_parsed.get("explanation", ""),
    )
