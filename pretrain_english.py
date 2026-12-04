"""Pretrain on packed English prose, then tune on English instruction examples."""
import argparse
import json
import os
import shutil
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pyarrow.parquet as parquet
import sentencepiece as sp
import torch
from torch.nn import functional as F

from decoder import Config, Decoder, conversation
from english_data import examples


def packed(path, tokenizer, size):
    ids = np.empty(size, dtype=np.int32)
    cursor = 0
    for batch in parquet.ParquetFile(path).iter_batches(batch_size=512, columns=["text"]):
        texts = [s for s in batch.column(0).to_pylist() if s and s.strip()]
        for row in tokenizer.encode(texts, add_eos=True, num_threads=2):
            length = min(len(row), size - cursor)
            ids[cursor:cursor+length] = row[:length]
            cursor += length
            if cursor == size:
                return torch.from_numpy(ids)
    raise ValueError(f"Only {cursor:,} tokens available in {path}")


def save(path, value):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    os.replace(tmp, path)


def run(data, out, budget, steps):
    out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    torch.manual_seed(17)
    tokenizer_path = out / "tokenizer.model"
    if not tokenizer_path.exists():
        shutil.copyfile(Path("runs/english/tokenizer.model"), tokenizer_path)
    tok = sp.SentencePieceProcessor(model_file=str(tokenizer_path))
    cfg = Config(vocab=tok.vocab_size(), width=128, heads=4, layers=4, context=128)
    model = Decoder(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    snapshot = out / "pretrain.pt"
    offset = 0
    elapsed = 0
    if snapshot.exists():
        state = torch.load(snapshot, weights_only=True)
        if state["budget"] != budget:
            raise ValueError("Use a separate output folder for a different token budget.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        offset, elapsed = state["tokens"], state["seconds"]
    # Each target token is seen once. The adjacent input token crosses block boundaries.
    if offset < budget:
        data_ids = packed(data / "train.parquet", tok, budget+1)
        started = time.perf_counter()
        while offset < budget:
            count = min(32*cfg.context, budget-offset)
            width = cfg.context if count % cfg.context == 0 else 1
            x = data_ids[offset:offset+count].long().view(-1,width)
            y = data_ids[offset+1:offset+count+1].long()
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x).flatten(0,1), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            offset += count
            if offset % (100*32*cfg.context) == 0 or offset == budget:
                seconds = elapsed + time.perf_counter()-started
                save(snapshot,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),
                                   tokens=offset,seconds=seconds,budget=budget))
                print(f"pretrain {offset:,}/{budget:,} tokens, {offset/seconds:.0f} tokens/s",flush=True)
    state = torch.load(snapshot, weights_only=True)
    valid = packed(data/"validation.parquet", tok, 8193).long()
    with torch.no_grad():
        prose_loss = F.cross_entropy(model(valid[:-1].view(-1,128)).flatten(0,1), valid[1:]).item()
    train, dev, _ = examples()
    def tensors(rows):
        pairs = [conversation(tok, row) for row in rows]
        width = max(len(x) for x,y in pairs)
        if width > cfg.context:
            raise ValueError("Instruction exceeds context")
        return (torch.tensor([x+[tok.pad_id()]*(width-len(x)) for x,y in pairs])[:,:-1],
                torch.tensor([y+[-100]*(width-len(y)) for x,y in pairs])[:,1:])
    x,y = tensors(train)
    vx,vy = tensors(dev)
    optimizer = torch.optim.AdamW(model.parameters(),lr=0.0008)
    torch.manual_seed(71)
    best = float("inf")
    for step in range(1,steps+1):
        idx = torch.randint(len(train),(24,))
        loss = F.cross_entropy(model(x[idx]).flatten(0,1),y[idx].reshape(-1))
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        if step%50==0 or step==steps:
            with torch.no_grad():
                score=F.cross_entropy(model(vx).flatten(0,1),vy.reshape(-1)).item()
            if score < best:
                best=score
                save(out/"best.pt",dict(model=model.state_dict(),config=asdict(cfg)))
            if step%250==0: print("instruction step",step,"validation loss",round(score,3),flush=True)
    report=dict(pretraining_targets=budget,pretraining_seconds=state["seconds"],
                tokens_per_second=budget/state["seconds"],validation_prose_loss=prose_loss,
                instruction_updates=steps,instruction_validation_loss=best,
                parameters=sum(p.numel() for p in model.parameters()))
    (out/"metrics.json").write_text(json.dumps(report,indent=2))
    print(report)

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("runs/pretrain-data"))
    p.add_argument("--out",type=Path,default=Path("runs/english-prose"))
    p.add_argument("--tokens",type=int,default=10_000_000)
    p.add_argument("--steps",type=int,default=1500)
    a=p.parse_args()
    run(a.data,a.out,a.tokens,a.steps)
