import math
import re
import unicodedata
from collections import Counter

STOPWORDS = frozenset(
    "a an the is are what where when how of in does do which for can you tell me".split()
)


def terms(text):
    text = unicodedata.normalize("NFC", text).casefold()
    words = "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text)
    return words.split()


def retrieve(document, question):
    chunks = []
    for line in document.splitlines():
        words = line.split()
        for start in range(0, len(words), 36):
            chunks.append(" ".join(words[start:start + 48]))
            if start + 48 >= len(words):
                break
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
        score = sum(math.log1p((len(counts)-frequencies[w]+0.5)/(frequencies[w]+0.5))
                    * row[w]*2.2/(row[w]+1.2*(0.25+0.75*length/max(1, average)))
                    for w in query.intersection(row))
        if score:
            if phrases:
                words = tokenized[i]
                score *= 1 + len(phrases.intersection(zip(words, words[1:]))) / len(phrases)
            scores.append((score, i))
    return [(i+1, chunks[i]) for _, i in sorted(scores, key=lambda item: -item[0])[:3]]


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
