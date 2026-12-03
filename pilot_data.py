"""Original synthetic conversations. The split holds out full number identities."""
import random

TEMPLATES = [
    ("Remember my number {}.", "I will remember {}.", "What is my number?", "Your number is {}."),
    ("నా సంఖ్య {}.", "మీ సంఖ్య {}.", "నా సంఖ్య ఏమిటి?", "మీ సంఖ్య {}."),
    ("मेरी संख्या {} है।", "आपकी संख्या {} है।", "मेरी संख्या क्या है?", "आपकी संख्या {} है।"),
]


def examples():
    numbers = list(range(10, 100))
    random.Random(42).shuffle(numbers)
    splits = []
    for group in (numbers[:70], numbers[70:80], numbers[80:]):
        rows = []
        for number in group:
            for pattern in TEMPLATES:
                rows.append([(role, phrase.format(number)) for role, phrase in
                             zip(('user', 'assistant', 'user', 'assistant'), pattern)])
        splits.append(rows)
    return splits
