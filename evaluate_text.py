"""Score held-out wording and record open-topic failures using actual decoding."""
import json
import os
from pathlib import Path
from app import load, reply
from text_data import examples


if __name__ == '__main__':
    os.environ.setdefault('MODEL_DIR', 'runs/text')
    model, tokenizer = load()
    groups = {}
    misses = []
    for row in examples()[2]:
        history = []
        for role, message in row[:-1]:
            history.append((role, message if role == 'user' else reply(model, tokenizer, history)))
        prompt = history[-1][1]
        response = reply(model, tokenizer, history)
        group = ('recall' if len(history)>1 else 'capitals' if prompt.startswith('Capital')
                 else 'stories' if 'tale' in prompt else 'officeholder')
        counts = groups.setdefault(group, [0, 0])
        counts[0] += response == row[-1][1]
        counts[1] += 1
        if response != row[-1][1]:
            misses.append(dict(question=prompt, expected=row[-1][1], actual=response))
    probes = ['who is pm of india', 'Who is the Prime Minister of India?',
              'Tell me a story about a robot.', 'Write a story.',
              'Write a short story about a boy who finds a lost robot.',
              'Write a short story about a dragon learning to swim.',
              'What causes tides?', 'What is the capital of Portugal?']
    report = dict(exact_matches=groups, misses=misses,
                  outputs={q:reply(model, tokenizer, [('user',q)]) for q in probes})
    path = Path(os.environ['MODEL_DIR'])/'generation.json'
    path.write_text(json.dumps(report,ensure_ascii=False,indent=2), encoding='utf8')
    print(json.dumps(dict(scores=groups,outputs=report['outputs']),ensure_ascii=True))
