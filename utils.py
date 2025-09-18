# utils.py
import re
from typing import List, Dict

def split_sentences_with_indices(text: str) -> List[Dict]:
    """
    Splits text into sentences and returns a list of dicts:
      {"text": <sentence>, "start": <start_index>, "end": <end_index>}
    Uses a simple regex; good enough for short news headlines/articles.
    """
    sentences = []
    if not text:
        return sentences

    # The regex finds runs that end with punctuation (or end-of-string)
    for match in re.finditer(r'[^.!?]+[.!?]?', text, flags=re.DOTALL):
        sentence = match.group().strip()
        if sentence:
            sentences.append({
                "text": sentence,
                "start": match.start(),
                "end": match.end()
            })
    return sentences
