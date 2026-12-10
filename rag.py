import math
import re
import unicodedata
from collections import Counter

STOPWORDS = frozenset(
    "a an the is are was were what where when how who of in does do which for can you "
    "tell me much please according to document says it about did has have "
    "be long would could should".split()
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
    headings = {}
    for index, line in enumerate(lines):
        heading = re.fullmatch(r" {0,3}(#{1,6})[ \t]+(.+?)\s*", line)
        if heading and len(heading[2]) <= 120:
            depth = len(heading[1])
            headings = {k: v for k, v in headings.items() if k < depth}
            headings[depth] = heading[2]
            headers = []
            continue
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
            body = " ".join(words[start:start + 48])
            chunks.append("\n".join([*headings.values(), body]))
            if start + 48 >= len(words):
                break
    return chunks


def one_edit_apart(a, b):
    """Allow one insertion, deletion, substitution, or adjacent transposition."""
    if abs(len(a) - len(b)) > 1:
        return False
    if len(a) > len(b):
        a, b = b, a
    i = next((i for i, char in enumerate(a) if char != b[i]), len(a))
    if len(a) != len(b):
        return a[i:] == b[i + 1:]
    return (a[i + 1:] == b[i + 1:] or
            (i + 1 < len(a) and a[i:i+2] == b[i:i+2][::-1] and a[i+2:] == b[i+2:]))


def corrected_query(question, vocab):
    original = [w for w in terms(question) if w not in STOPWORDS]
    corrections = {}
    for word in set(original) - vocab:
        if 5 <= len(word) <= 32 and word.isalpha():
            alternatives = [w for w in vocab if w.isalpha() and one_edit_apart(word, w)]
            if len(alternatives) == 1:
                corrections[word] = alternatives[0]
    return [corrections.get(word, word) for word in original]


def retrieve(document, question, *, relaxed=False, limit=3):
    return rank_passages(passages(document), question, relaxed=relaxed, limit=limit)


# Keep identifiers intact when punctuation would split them into common pieces.
IDENTIFIER = re.compile(r"\b(?=[a-z0-9-]*[a-z])(?=[a-z0-9-]*[0-9])[a-z0-9]+(?:-[a-z0-9]+)*\b", re.I)


def rank_passages(chunks, question, *, relaxed=False, limit=3):
    if not chunks or limit <= 0:
        return []
    tokens = [terms(chunk) for chunk in chunks]
    counts = [Counter(words) for words in tokens]
    df = Counter(w for row in counts for w in row)
    ordered = corrected_query(question, df.keys())
    query = set(ordered)
    if not query:
        return []
    idf = {w: math.log1p((len(chunks) - df[w] + 0.5) / (df[w] + 0.5)) for w in query}
    avg_len = sum(map(len, tokens)) / len(chunks)
    identifiers = {code.casefold() for code in IDENTIFIER.findall(question)}
    candidates = []
    for i, row in enumerate(counts):
        matched = query.intersection(row)
        if not matched or (not relaxed and
                (len(matched) < min(2, len(query)) or len(matched) * 2 < len(query))):
            continue
        if identifiers and not relaxed:
            present = {code.casefold() for code in IDENTIFIER.findall(chunks[i])}
            if not identifiers.issubset(present):
                continue
        norm = 1.2 * (0.25 + 0.75 * len(tokens[i]) / max(1, avg_len))
        score = sum(idf[w] * row[w] * 2.2 / (row[w] + norm) for w in matched)
        candidates.append((score, i))
    candidates.sort(key=lambda item: -item[0])
    if not candidates:
        return []
    peak = candidates[0][0]
    pairs = set(zip(ordered, ordered[1:]))
    weight = sum(idf.values())
    reranked = []
    seen_text = set()
    for base, i in candidates:
        if chunks[i] in seen_text:
            continue
        seen_text.add(chunks[i])
        sentence_scores = []
        for sentence in re.split(r"(?<=[.!?])\s+|\n+", chunks[i]):
            words = [w for w in terms(sentence) if w not in STOPWORDS]
            covered = sum(idf[w] for w in query.intersection(words)) / weight
            adjacent = len(pairs.intersection(zip(words, words[1:]))) / max(1, len(pairs))
            sentence_scores.append(covered + 0.4 * adjacent)
        coverage = sum(idf[w] for w in query.intersection(counts[i])) / weight
        score = 0.35 * base / peak + coverage + max(sentence_scores)
        reranked.append((score, i))
        if len(reranked) >= max(32, 4 * limit):
            break
    reranked.sort(key=lambda item: -item[0])
    return [(i + 1, chunks[i]) for _, i in reranked[:limit]]


def focused_excerpt(passage, question):
    sentences = re.split(r"(?<=[.!?।])\s+", passage)
    if len(sentences) == 1:
        return passage
    query = set(corrected_query(question, set(terms(passage))))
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
