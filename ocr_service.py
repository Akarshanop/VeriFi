# ocr_service.py
import io
import os
from typing import Optional, List, Dict
from fastapi import APIRouter, File, UploadFile, Form, HTTPException
from PIL import Image
import pytesseract
import logging

from utils import split_sentences_with_indices
from vertex_ai import call_gemini_with_json, map_words_to_sentence_boxes
from model import AnalyzeResponse, Highligh, RelatedArticle, OCRWord

router = APIRouter()
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

USE_VISION = os.getenv("USE_GOOGLE_VISION", "true").lower() in ("1", "true", "yes")

def ocr_with_vision(image_bytes: bytes, lang: str = "eng") -> Dict:
    """
    Returns:
      {
        "text": "<full detected text>",
        "words": [{"text": "word", "bbox": [[x1,y1],[x2,y2],[x3,y3],[x4,y4]]}, ...]
      }
    Note: Coordinates are integers in pixel coordinates relative to the image size.
    """
    try:
        from google.cloud import vision
    except Exception as e:
        raise RuntimeError("google-cloud-vision not installed or not importable") from e

    client = vision.ImageAnnotatorClient()
    image = vision.Image(content=image_bytes)
    response = client.document_text_detection(image=image)

    if response.error.message:
        raise RuntimeError(f"Vision API error: {response.error.message}")

    full_text = response.full_text_annotation.text or ""

    words_list = []
    # iterate pages/blocks/paragraphs/words for bounding boxes
    for page in response.full_text_annotation.pages:
        for block in page.blocks:
            for paragraph in block.paragraphs:
                for word in paragraph.words:
                    w_text = "".join([s.text for s in word.symbols])
                    vertices = word.bounding_box.vertices
                    bbox = []
                    for v in vertices:
                        x = getattr(v, "x", 0) or 0
                        y = getattr(v, "y", 0) or 0
                        bbox.append([int(x), int(y)])
                    # ensure 4 points
                    while len(bbox) < 4:
                        bbox.append(bbox[-1] if bbox else [0, 0])
                    words_list.append({"text": w_text, "bbox": bbox})
    return {"text": full_text, "words": words_list}


def ocr_with_pytesseract(image_bytes: bytes, lang: str = "eng") -> Dict:
    """
    Fallback OCR using pytesseract.
    Returns same structure as ocr_with_vision but best-effort bounding boxes.
    """
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    text = pytesseract.image_to_string(image, lang=lang)

    words = []
    try:
        data = pytesseract.image_to_data(image, lang=lang, output_type=pytesseract.Output.DICT)
        n = len(data.get("text", []))
        for i in range(n):
            w = (data["text"][i] or "").strip()
            if not w:
                continue
            x, y, wbox, hbox = int(data["left"][i] or 0), int(data["top"][i] or 0), int(data["width"][i] or 0), int(data["height"][i] or 0)
            bbox = [[x, y], [x + wbox, y], [x + wbox, y + hbox], [x, y + hbox]]
            words.append({"text": w, "bbox": bbox})
    except Exception:
        words = []

    return {"text": text, "words": words}


@router.post("/process", response_model=AnalyzeResponse)
async def process_input(
    user_id: str = Form(...),
    lang: Optional[str] = Form("en"),
    image: Optional[UploadFile] = File(None),
    text: Optional[str] = Form(None),
):
    """
    Process either image -> OCR -> analyze OR plain text -> analyze.
    Returns AI result plus optional ocr_words list and sentence_boxes for client highlighting.
    """
    if (image is None and not text) or (image is not None and text):
        raise HTTPException(
            status_code=400,
            detail="You must provide exactly one of 'text' or 'image'."
        )

    ocr_words: List[OCRWord] = []
    plain_text = ""

    if image:
        contents = await image.read()
        ocr_result = None
        if USE_VISION:
            try:
                ocr_result = ocr_with_vision(contents, lang=("eng" if "en" in (lang or "") else "eng"))
                logger.debug("Vision OCR succeeded: %d words", len(ocr_result.get("words", [])))
            except Exception as e:
                logger.warning("Vision OCR failed, falling back to pytesseract: %s", e)
                try:
                    ocr_result = ocr_with_pytesseract(contents, lang=("eng" if "en" in (lang or "") else "eng"))
                except Exception as e2:
                    logger.exception("pytesseract fallback failed")
                    raise HTTPException(status_code=500, detail=f"OCR failed: {e2}")
        else:
            try:
                ocr_result = ocr_with_pytesseract(contents, lang=("eng" if "en" in (lang or "") else "eng"))
            except Exception as e:
                logger.exception("pytesseract OCR failed")
                raise HTTPException(status_code=500, detail=f"OCR failed: {e}")

        plain_text = ocr_result.get("text", "") or ""
        # Convert to OCRWord model instances
        for w in ocr_result.get("words", []):
            if not w.get("text"):
                continue
            # ensure bbox ints and shape
            bbox = [[int(pt[0]), int(pt[1])] for pt in w.get("bbox", [])][:4]
            while len(bbox) < 4:
                bbox.append(bbox[-1] if bbox else [0, 0])
            ocr_words.append(OCRWord(text=w["text"], bbox=bbox))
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
                text=s.get("text", "") if isinstance(s, dict) else s.get("sentence", ""),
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
            ocr_words=[w.dict() for w in ocr_words] if ocr_words else None,
            sentence_boxes=None,  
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

    sentence_boxes = map_words_to_sentence_boxes(plain_text, [w.dict() for w in ocr_words] if ocr_words else [], sentences)

    return AnalyzeResponse(
        score=int(ai_parsed.get("score", 0)),
        verdict=True if ai_parsed.get("verdict") == "likely_true" else False,
        Highlighs=highlights,
        related_articles=related_articles,
        explanation=ai_parsed.get("explanation", ""),
        ocr_words=[w.dict() for w in ocr_words] if ocr_words else None,
        sentence_boxes=sentence_boxes,
    )
