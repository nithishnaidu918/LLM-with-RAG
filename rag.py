import math
import re
import unicodedata
from collections import Counter

STOPWORDS = frozenset(
    "a an the is are was were what where when how who of in does do which for can you "
    "tell me much please according to document says it about".split()
)

VARIANTS = {
    "fees": "cost", "fee": "cost", "price": "cost", "costs": "cost",
    "due": "deadline", "deadlines": "deadline", "applications": "application",
    "opens": "open", "opening": "open", "closes": "close", "closing": "close",
    "employees": "employee", "staff": "employee", "refunds": "refund",
    "begins": "start", "starts": "start", "purchase": "buy", "purchased": "buy",
    "contacting": "contact", "emailing": "email", "required": "mandatory",
}

def terms(text):
    text = unicodedata.normalize("NFC", text).casefold()
    words = "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text)
    return [VARIANTS.get(word, word) for word in words.split()]


def passages(document):
    chunks = []
    # Attach a short heading to its value when a plain-text export split the line.
    document = re.sub(r"(?m)^([^\n]{1,90}:)[ \t]*\r?\n[ \t]*(?=\S)", r"\1 ", document)
    lines = document.splitlines()
    headers = []
    for index, line in enumerate(lines):
        if "|" in line:
            cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
            if all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells):
                continue
            if index+1 < len(lines) and re.fullmatch(r"[\s|:\-]+", lines[index+1]) and "|" in lines[index+1]:
                headers = cells
                continue
            if headers and len(headers) == len(cells):
                line = "; ".join(f"{key}: {value}" for key, value in zip(headers, cells))
        else:
            headers = []
        words = line.split()
        for start in range(0, len(words), 36):
            chunks.append(" ".join(words[start:start + 48]))
            if start + 48 >= len(words):
                break
    return chunks


def retrieve(document, question, *, relaxed=False, limit=3):
    chunks = passages(document)
    query_terms = terms(question)
    query = set(query_terms) - STOPWORDS
    if not query:
        return []
    phrases = {pair for pair in zip(query_terms, query_terms[1:])
               if all(word in query for word in pair)}
    tokenized = [terms(chunk) for chunk in chunks]
    counts = [Counter(words) for words in tokenized]
    frequencies = Counter(word for row in counts for word in query.intersection(row))
    average = sum(map(lambda row: sum(row.values()), counts)) / max(1, len(counts))
    scores = []
    for i, row in enumerate(counts):
        length = sum(row.values())
        matches = query.intersection(row)
        if not relaxed and (len(matches) < min(2, len(query)) or len(matches) * 2 < len(query)):
            continue
        score = sum(math.log1p((len(counts)-frequencies[w]+0.5)/(frequencies[w]+0.5))
                    * row[w]*2.2/(row[w]+1.2*(0.25+0.75*length/max(1, average)))
                    for w in matches)
        if score:
            if phrases:
                words = tokenized[i]
                score *= 1 + len(phrases.intersection(zip(words, words[1:]))) / len(phrases)
            scores.append((score, i))
    return [(i+1, chunks[i]) for _, i in sorted(scores, key=lambda item: -item[0])[:limit]]


def focused_excerpt(passage, question):
    sentences = re.split(r"(?<=[.!?।])\s+", passage)
    if len(sentences) == 1:
        return passage
    query = set(terms(question)) - STOPWORDS
    scores = [len(query.intersection(terms(sentence))) for sentence in sentences]
    best = max(scores)
    if not best or scores.count(best) != 1:
        return None
    index = scores.index(best)
    # Preserve supporting context when the next sentence refers back to this one.
    if index + 1 < len(sentences) and re.match(
        r"(it|its|they|their|this|these|he|she)\b", sentences[index + 1], re.I
    ):
        return sentences[index] + " " + sentences[index + 1]
    return sentences[index]


def contextual_quote(passage, quote):
    """Keep a reader's excerpt inside the sentence that supplies its conditions."""
    start = passage.index(quote)
    end = start + len(quote)
    left, right = 0, len(passage)
    for boundary in re.finditer(r"(?<=[.!?])\s+", passage):
        if boundary.end() <= start:
            left = boundary.end()
        elif boundary.start() >= end:
            right = boundary.start()
            break
    return passage[left:right].strip()
