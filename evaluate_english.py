"""Compare raw checkpoint generations with reference answers and unfamiliar questions."""
import argparse
import json
import os
from pathlib import Path

from app import load, reply
from english_data import examples

# All six topics are absent from the English instruction examples.
UNSEEN = [
    ("What instrument measures atmospheric pressure?", "barometer"),
    ("Which planet is famous for its bright rings?", "saturn"),
    ("What is the largest ocean on Earth?", "pacific"),
    ("What gas makes up most of Earth's atmosphere?", "nitrogen"),
    ("Which organ pumps blood around the body?", "heart"),
    ("What is the chemical symbol for gold?", "au"),
]

def evaluate(folder):
    os.environ["MODEL_DIR"] = str(folder)
    load.cache_clear()
    model, tokenizer = load()
    scores = {}
    for row in examples()[2]:
        history = []
        for role, text in row[:-1]:
            history.append((role, text if role == "user" else reply(model,tokenizer,history)))
        question = history[-1][1]
        group = ("recall" if len(history)>1 else "capitals" if question.startswith("Capital")
                 else "stories" if "tale" in question else "definitions" if "describe" in question else "other")
        answer = reply(model,tokenizer,history)
        count = scores.setdefault(group,[0,0])
        count[0] += answer == row[-1][1]
        count[1] += 1
    import re
    probes = []
    for question, keyword in UNSEEN:
        answer = reply(model,tokenizer,[("user",question)])
        probes.append(dict(question=question,answer=answer,expected=keyword,
                           contains_keyword=bool(re.search(r"\b"+keyword+r"\b",answer.lower()))))
    report = dict(checkpoint=str(folder),held_out_exact=scores,unseen=probes)
    print(json.dumps(report,ensure_ascii=True),flush=True)
    return report

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folders",nargs="+",type=Path)
    for f in p.parse_args().folders:
        (f/"english_eval.json").write_text(json.dumps(evaluate(f),indent=2),encoding="utf8")
