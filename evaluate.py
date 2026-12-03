import json
import torch
from app import load, reply
from decoder import conversation
from pilot_data import examples


def evaluate():
    model, tok = load()
    for text in ['Hello world', 'తెలుగు భాష', 'हिन्दी भाषा']:
        assert tok.decode(tok.encode(text)) == text
    turns = examples()[2]
    ids = torch.tensor([conversation(tok, turns[0])[0]])
    with torch.no_grad():
        torch.testing.assert_close(model(ids)[:, :5], model(ids[:, :5]), atol=1e-5, rtol=1e-4)
    correct = [0, 0, 0]
    for i, row in enumerate(turns):
        first = reply(model, tok, row[:1])
        history = [row[0], ('assistant', first), row[2]]
        answer = reply(model, tok, history)
        correct[i % 3] += answer == row[3][1]
    print(json.dumps(dict(zip(['English', 'Telugu', 'Hindi'], correct))), 'out of 10 each')


if __name__ == '__main__':
    evaluate()
