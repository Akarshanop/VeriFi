import re
from typing import List, Dict

def split_sentences_with_indices(text: str) -> List[Dict]:
    sentences = []
    for match in re.finditer(r'[^.!?]+[.!?]?', text):
        sentence = match.group().strip()
        if sentence:
            sentences.append({
                "sentence": sentence,
                "start": match.start(),
                "end": match.end()
            })
    return sentences


