import argparse
import json
import math
import os
from pathlib import Path
from dataclasses import asdict
import sentencepiece as sp
import torch
from torch.nn import functional as F
from decoder import Config, Decoder, conversation
from pilot_data import examples


def run(folder, steps, resume, corpus='pilot'):
    folder.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(17)
    torch.set_num_threads(2)
    if corpus == 'english':
        from english_data import examples as english_examples
        train, valid, test = english_examples()
    elif corpus == 'text':
        from text_data import examples as text_examples
        train, valid, test = text_examples()
    else:
        train, valid, test = examples()
    prefix = folder / 'tokenizer'
    latest = folder / 'latest.pt'
    if not resume and any(folder.iterdir()):
        raise SystemExit('Choose an empty output folder or pass --resume.')
    if not resume:
        sp.SentencePieceTrainer.train(
            sentence_iterator=(s for row in train for _, s in row),
            model_prefix=str(prefix), vocab_size=1400 if corpus != 'pilot' else 440, model_type='bpe',
            byte_fallback=True, character_coverage=1.0, pad_id=3,
            control_symbols=['<user>', '<assistant>'], split_digits=True,
            hard_vocab_limit=False, minloglevel=2)
    tok = sp.SentencePieceProcessor(model_file=str(prefix) + '.model')
    cfg = Config(tok.vocab_size())
    model = Decoder(cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001 if corpus == 'english' else 0.002)

    def encode(rows):
        pairs = [conversation(tok, row) for row in rows]
        length = max(len(ids) for ids, _ in pairs)
        assert length <= cfg.context
        def pad(seq, value):
            return seq + [value] * (length - len(seq))
        ids = torch.tensor([pad(x, tok.pad_id()) for x, _ in pairs])
        targets = torch.tensor([pad(y, -100) for _, y in pairs])
        return ids[:, :-1], ids[:, 1:].masked_fill(ids[:, 1:] == tok.pad_id(), -100), targets[:, 1:]

    tr, va, te = map(encode, (train, valid, test))
    def loss(batch, target):
        return F.cross_entropy(model(batch[0]).flatten(0, 1), batch[target].reshape(-1))
    start, best = 0, math.inf
    if resume:
        state = torch.load(latest, weights_only=True)
        model.load_state_dict(state['model'])
        opt.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        start, best = state['step'], state['best']
        if steps != state['steps']:
            raise ValueError('Resume with the original --steps.')
    def save(name, state):
        tmp = folder / (name + '.tmp')
        torch.save(state, tmp)
        os.replace(tmp, folder / name)
    for i in range(start, steps):
        target = 1 if i < steps // 2 else 2
        indices = torch.randint(len(train), (16,))
        value = loss(tuple(t[indices] for t in tr), target)
        opt.zero_grad()
        value.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (i+1) % 25 == 0 or i+1 == steps:
            with torch.no_grad():
                val = loss(va, 2).item()
            if target == 2 and val < best:
                best = val
                save('best.pt', dict(config=asdict(cfg), model=model.state_dict()))
            save('latest.pt', dict(step=i+1, steps=steps, best=best, model=model.state_dict(),
                                   optimizer=opt.state_dict(), rng=torch.get_rng_state()))
            print(i+1, 'train', round(value.item(), 4), 'validation assistant loss', round(val, 4), flush=True)
    model.load_state_dict(torch.load(folder/'best.pt', weights_only=True)['model'])
    with torch.no_grad():
        test_loss = loss(te, 2).item()
    report = dict(steps=steps, parameters=sum(p.numel() for p in model.parameters()),
                  best_validation_loss=best, test_loss=test_loss, test_perplexity=math.exp(test_loss))
    (folder/'metrics.json').write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, default=Path('runs/pilot'))
    p.add_argument('--steps', type=int, default=300)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--corpus', choices=['text','pilot','english'], default='pilot')
    args = p.parse_args()
    if args.steps < 2:
        p.error('--steps must be at least 2')
    run(args.out, args.steps, args.resume, args.corpus)
