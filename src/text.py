"""Split text into sentences and documents into chunks, keeping character offsets.

Offsets matter because the hallucination labels are character positions: a
sentence can only be labelled correctly if we know exactly where it sits.
"""

import re

# Sentence-ending punctuation, optional closing quotes or brackets, then the
# end of the line, or a space followed by something that can start a sentence.
# A citation such as "(Passage 2)" after the full stop stays with its sentence.
BOUNDARY = re.compile(
    r"[.!?]+[\"'”’)\]*]*"
    r"(?:\s*\((?:[Ss]ee )?[Pp]assages?\s[^()]*\)\.?)?"
    r"(?=\s+[\"'“‘(\[*•-]*[A-Z0-9]|\s*$)"
)

# Words whose final full stop does not end a sentence.
ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "st", "vs", "e.g", "i.e", "fig",
    "approx", "inc", "ltd", "co", "jr", "sr", "gen", "sen", "rep", "gov", "sgt",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct", "nov",
    "dec", "u.s", "u.k", "u.n", "a.m", "p.m",
}

LIST_MARKER = re.compile(r"[\s*•-]*\d{1,2}[.)]")
TEMPERATURE = re.compile(r"(\d|°|degrees)\s*[FC]\.$")


def _ends_sentence(text, start, end):
    """Decide whether the punctuation ending at `end` really ends a sentence.

    `start` is where the current sentence begins.
    """
    before = text[start:end]
    # "1. Preheat the oven": the number belongs to the step that follows it.
    if LIST_MARKER.fullmatch(before):
        return False
    if not before.endswith("."):
        return True
    last_word = before.split()[-1].lstrip("(\"'“‘[").rstrip(".")
    # "No. 5" is a number, but "No. According to..." ends a sentence.
    if last_word == "No":
        return not text[end:].lstrip()[:1].isdigit()
    if last_word.lower() in ABBREVIATIONS:
        return False
    # "J. Smith" is an initial, but "350 degrees F. Bake" ends a sentence.
    if len(last_word) == 1 and last_word.isupper():
        return bool(TEMPERATURE.search(before))
    return True


def split_sentences(text):
    """Return the (start, end) offsets of each sentence in `text`.

    A line break always ends a sentence, so list items are separate sentences.
    Pieces without any letter or digit (such as "---") are dropped.
    """
    sentences = []
    for line in re.finditer(r"[^\r\n]+", text):
        start = line.start()
        ends = [
            match.end() for match in BOUNDARY.finditer(text, line.start(), line.end())
        ]
        for end in ends + [line.end()]:
            if end != line.end() and not _ends_sentence(text, start, end):
                continue
            piece = text[start:end]
            if any(char.isalnum() for char in piece):
                # Trim surrounding whitespace so that offsets are tight.
                left = start + len(piece) - len(piece.lstrip())
                sentences.append((left, start + len(piece.rstrip())))
            start = end
    return sentences


def _split_long_sentence(text, start, end, max_words):
    """Cut a sentence longer than `max_words` into consecutive word windows."""
    words = [
        (start + m.start(), start + m.end()) for m in re.finditer(r"\S+", text[start:end])
    ]
    return [
        (words[i][0], words[min(i + max_words, len(words)) - 1][1])
        for i in range(0, len(words), max_words)
    ]


def chunk_text(text, max_words):
    """Return (start, end) offsets of overlapping chunks of whole sentences.

    Sentences are packed together up to `max_words`. Each new chunk repeats the
    last sentence of the previous one when it fits, so that evidence spread over
    two neighbouring sentences is not always cut apart.
    """
    units = []
    for start, end in split_sentences(text):
        units.extend(_split_long_sentence(text, start, end, max_words))
    lengths = [len(text[start:end].split()) for start, end in units]

    chunks, first = [], 0
    while first < len(units):
        last, total = first, lengths[first]
        while last + 1 < len(units) and total + lengths[last + 1] <= max_words:
            last += 1
            total += lengths[last]
        chunks.append((units[first][0], units[last][1]))
        if last + 1 == len(units):
            break
        # Overlap by one sentence, unless that would leave no room to advance.
        overlaps = last > first and lengths[last] + lengths[last + 1] <= max_words
        first = last if overlaps else last + 1
    return chunks
