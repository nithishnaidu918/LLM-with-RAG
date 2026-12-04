"""Map familiar English paraphrases to verified prompts for the small decoder."""
import json
import os
import re
from functools import lru_cache
from pathlib import Path

FILLER = set("""a an the of on for to about is are does do me you my can could would i was
please describe explain briefly what who which how define means mean meaning tell name
write generate make up little small short simple in words help understand like storytext
some current give city question answer""".split())
ALIASES = {"stoy":"story", "tale":"story", "stories":"story", "generaete":"generate",
           "artificial intelligence":"ai", "america":"usa", "united states":"usa",
           "us":"usa", "prime minister":"pm", "american":"usa"}

def signature(question):
    text = re.sub(r"['’]s\b", "", question.lower())
    # Normalize common requests for an explanation without dropping topic qualifiers.
    text = re.sub(r"\b(?:in (?:plain|simple) english|in everyday terms|in laymans terms)\b", "", text)
    text = re.sub(r"\b(?:a quick overview of|a simple explanation of|walk me through)\b", "explain", text)
    text = re.sub(r"^break (.+?) down for me[?.! ]*$", r"explain \1", text)
    for phrase, canonical in ALIASES.items():
        text = re.sub(r"\b" + phrase + r"\b", canonical, text)
    tokens = [w for w in re.findall(r"[\w]+", text) if w not in FILLER]
    return " ".join(sorted(tokens))

@lru_cache(maxsize=2)
def read_index(folder):
    return json.loads((Path(folder)/"prompts.json").read_text(encoding="utf8"))

def supported_turns(turns, folder):
    question = turns[-1][1]
    # Number recall needs the preceding reminder; other trained tasks are single-turn.
    if re.fullmatch(r"remember my number \d\d[.!?]?", question.strip(), re.I):
        return [turns[-1]]
    if re.fullmatch(r"what is my number[.!?]?", question.strip(), re.I):
        for i in range(len(turns)-3, -1, -2):
            if re.fullmatch(r"remember my number \d\d[.!?]?", turns[i][1].strip(), re.I):
                return [turns[i], turns[i+1], turns[-1]]
        return None
    prompt = read_index(folder).get(signature(question))
    return [('user', prompt)] if prompt else None

def build(folder):
    from app import load, reply
    from english_data import examples
    os.environ["MODEL_DIR"] = str(folder)
    model, tokenizer = load()
    candidates = {}
    for row in examples()[0]:
        if len(row) != 2:
            continue
        question, answer = row[0][1], row[1][1]
        candidates.setdefault(signature(question), {}).setdefault(answer, []).append(question)
    index = {}
    for key, answers in candidates.items():
        if not key or len(answers) != 1:
            continue
        answer, prompts = next(iter(answers.items()))
        for prompt in prompts:
            if reply(model, tokenizer, [('user', prompt)]) == answer:
                index[key] = prompt
                break
    (folder/'prompts.json').write_text(json.dumps(index,indent=2),encoding='utf8')
    print(len(index), 'verified prompt patterns')

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    build(parser.parse_args().folder)
