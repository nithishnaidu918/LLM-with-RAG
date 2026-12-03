import os
from functools import lru_cache
from pathlib import Path
from threading import Lock
import sentencepiece as sp
import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from typing import Literal
from decoder import Config, Decoder, conversation
from rag import focused_excerpt, retrieve
from fastapi import Request
from starlette.concurrency import run_in_threadpool

app = FastAPI()
lock = Lock()


@app.get('/vision')
def photo_page():
    return FileResponse(Path(__file__).with_name('vision.html'))


@app.post('/api/vision')
async def recognize_photo(request: Request):
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > 5 * 1024 * 1024:
            raise HTTPException(413, 'Choose a photo under 5 MiB.')
        raw.extend(chunk)
    def predict():
        from vision import INFERENCE_LOCK, classify, read_photo
        try:
            photo = read_photo(raw)
            with INFERENCE_LOCK:
                return {'predictions': classify(photo)}
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        except (OSError, ImportError) as exc:
            raise HTTPException(503, 'Vision dependencies or model weights are unavailable.') from exc
    return await run_in_threadpool(predict)


class Turn(BaseModel):
    role: Literal['user', 'assistant']
    content: str = Field(min_length=1, max_length=4096)


class Chat(BaseModel):
    messages: list[Turn] = Field(min_length=1, max_length=81)


@lru_cache
def load():
    path = Path(os.getenv('MODEL_DIR', 'runs/text'))
    state = torch.load(path/'best.pt', map_location='cpu', weights_only=True)
    tok = sp.SentencePieceProcessor(model_file=str(path/'tokenizer.model'))
    model = Decoder(Config(**state['config']))
    model.load_state_dict(state['model'])
    torch.set_num_threads(2)
    return model.eval(), tok


@torch.inference_mode()
def reply(model, tok, turns):
    limit = model.cfg.context
    while True:
        ids, _ = conversation(tok, turns)
        ids.append(tok.piece_to_id('<assistant>'))
        if len(ids) <= limit - 32:
            break
        if len(turns) == 1:
            raise ValueError('This message exceeds the pilot context window.')
        turns = turns[2:]
    generated = []
    for _ in range(min(64, limit - len(ids))):
        logits = model(torch.tensor([ids]), last_only=True)[0, -1]
        token = logits.argmax().item()
        if tok.is_control(token):
            break
        generated.append(token)
        ids.append(token)
    return tok.decode(generated)


@app.get('/')
def home():
    return FileResponse(Path(__file__).with_name('chat.html'))


class DocumentQuestion(BaseModel):
    document: str = Field(min_length=1, max_length=120000)
    question: str = Field(min_length=1, max_length=1000)


@app.get('/documents')
def documents():
    return FileResponse(Path(__file__).with_name('documents.html'))


@app.post('/api/documents/ask')
def ask_document(body: DocumentQuestion):
    sources = retrieve(body.document, body.question)
    if not sources:
        return dict(answer="No matching passage found.", mode="no_match", sources=[])
    number, passage = sources[0]
    evidence = [dict(chunk=i, text=s) for i, s in sources]
    excerpt = focused_excerpt(passage, body.question)
    if excerpt:
        return dict(answer=excerpt, mode="excerpt", citation=number, sources=evidence)
    with lock:
        model, tok = load()
        tokens = tok.encode(passage)
        while tokens:
            context = tok.decode(tokens)
            prompt = f"Quote the answer from this passage.\n{context}\nQuestion: {body.question}"
            try:
                draft = reply(model, tok, [('user', prompt)]).strip()
                break
            except ValueError:
                tokens = tokens[:-8]
        else:
            draft = ""
    quoted = len(draft.split()) >= 2 and draft in passage
    return dict(answer=draft if quoted else passage, mode="decoder_quote" if quoted else "excerpt",
                citation=number, sources=evidence)


@app.post('/api/chat')
def chat(body: Chat):
    turns = [(m.role, m.content) for m in body.messages]
    if len(turns) % 2 == 0 or any(role != ('assistant' if i % 2 else 'user')
                                   for i, (role, _) in enumerate(turns)):
        raise HTTPException(422, 'Send alternating turns ending with a user message.')
    with lock:
        try:
            return {'answer': reply(*load(), turns)}
        except FileNotFoundError:
            raise HTTPException(503, 'Train a checkpoint before starting chat.')
        except ValueError as exc:
            raise HTTPException(422, str(exc))
