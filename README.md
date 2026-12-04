# Aiayn

I built Aiayn to understand three engineering problems behind an AI assistant. How does a Transformer learn to predict its next token? How can a document answer point back to the words that support it? How can an image classifier recognize a new category from its name?

Aiayn runs all three workflows in a local FastAPI app. I wrote and trained the English language model from random initialization, built the document retrieval and citation pipeline, and implemented a vision classifier around a pretrained CLIP encoder.

## 1. Building the language model from scratch

My starting point was the multi-head attention mechanism in [Attention Is All You Need](https://arxiv.org/abs/1706.03762). For text generation I built a **decoder-only Transformer** with causal self-attention, learned position embeddings and a next-token prediction objective.

| English checkpoint | Configuration |
|---|---|
| Trainable parameters | 481,248 |
| Decoder blocks | 3 |
| Hidden width | 96 |
| Attention heads | 4, with 24 dimensions per head |
| Feed-forward width | 384 |
| Context window | 128 tokens |

1. **Tokenize the training conversations.** I trained a SentencePiece BPE tokenizer on the training split. Each conversation becomes a token sequence with user, assistant and end-of-turn markers.
2. **Build a causal attention block.** Each token starts with a token embedding and a learned position embedding. A linear layer projects the normalized hidden states into queries, keys and values. I split those projections into four heads and use PyTorch’s scaled dot-product attention with a causal mask. This keeps the target token hidden when predicting it. Each block combines the attention output with a residual connection, then applies a second normalization and a GELU feed-forward network.
3. **Train the decoder.** The first half of training predicts the next token throughout the conversation. The second half scores assistant replies, with user tokens excluded from the loss. I used AdamW, gradient clipping and validation loss to select the checkpoint. The input embeddings also serve as the output projection.
4. **Generate and evaluate.** At inference the decoder chooses the highest-scoring next token, appends it, and repeats. I evaluate generated answers separately from token loss. For number recall, the test feeds the model its own first reply before asking the follow-up.

The **Aiayn English only** setting runs the custom checkpoint. The server maps familiar phrasings to prompts previously verified against that checkpoint, then the decoder generates the answer. For example, “Break photosynthesis down for me” produces an explanation of how plants use light, water and carbon dioxide to make sugars. In the default **Aiayn** setting, broader questions can go to a separately installed Qwen model through Ollama.

[Decoder and attention](decoder.py) · [Training loop](train.py) · [English examples](english_data.py) · [Prompt matching](english_chat.py) · [Generation evaluation](evaluate_english.py)

## 2. Building retrieval and citation checking

For document Q&A, I wrote the passage splitter, BM25 ranking and citation checks in Python. A user uploads a text or Markdown document and asks a question. The answer links back to numbered passages in that upload.

- **Prepare the document.** Split long lines into overlapping 48-word passages with a 36-word stride. Attach short headings to their values and preserve Markdown column labels alongside table cells.
- **Find evidence.** Normalize search terms, rank passages with BM25 and boost adjacent terms that occur in the same order. Short documents can go directly to the local reader. For longer documents the reader gets ranked passages and nearby context within a fixed budget.
- **Validate the answer.** The reader proposes a passage number and an exact quote. The server checks both, then restores the surrounding sentence so that a partial quote retains conditions and exceptions. If the reader is unavailable, the lexical path can return a cited excerpt. Questions with insufficient evidence can return no match.

For example, if a policy says “Buyers are not eligible for a refund unless the item arrived damaged,” quoting only “eligible for a refund” reverses its meaning. A regression test exercises precisely that case. Other checks cover table lookups, multi-part questions, invented values and missing information. A verified quotation still needs to be relevant to the question.

[Retriever](rag.py) · [Document reader and API](app.py) · [Regression tests](test_rag.py)

## 3. Building image recognition with CLIP

I built the image input, scoring and classification pipeline using pretrained [OpenAI CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) weights. The default classifier accepts JPEG, PNG or WebP photos and returns the top three matches from 178 labels, including 161 animal categories. It ranks the whole photo. An animal outside the list can still receive a close-looking label.

For a flower photo, the system encodes the image once and compares its normalized embedding with cached text embeddings such as *a photo of a flower*. It scales the similarity scores and ranks the labels. The resulting scores are relative to that vocabulary. On supported CPUs, the default path uses dynamic 8-bit quantization for the image encoder’s linear layers.

For custom categories, I also wrote a fast.ai training path. It extracts frozen CLIP features from labeled training and validation folders, trains a linear classification head with cross-entropy, and saves the weights and label order together.

[Image inference](vision.py) · [Custom classifier training](train_vision.py)

## What I measured

| Check | Result |
|---|---|
| English decoder training | 2,000 updates; held-out assistant-token perplexity **2.00** |
| Raw checkpoint generation | **10/10** English recall prompts and **24/48** capital questions matched exactly |
| Unfamiliar questions | **0/6** general-knowledge probes produced the expected keyword |
| App regression suite | **20 checks** covering document answers, citation validation and chat identity |
| Animal photo check | On two cheetah photos, one lion and one raccoon, the original classifier returned cat four times. The expanded vocabulary ranked the correct animal first on 3/4 and in the top three on 4/4. One adult cheetah ranked behind snow leopard. Building, flower and person still ranked first on the three comparison photos. |
| Earlier vision CPU smoke test | Building, flower and person each ranked first on one labeled example. Median warm inference across 15 predictions went from **350 ms to 237 ms** with quantization. |

The generation results explain why the app offers two chat paths. A low loss on short, familiar conversations can coexist with poor answers on unseen topics. The photo checks cover three animal types. Accuracy across the full vocabulary still needs a representative labeled test set.

## Run locally

From the repository root on Windows with Python 3.11:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt -r requirements-vision.txt
.\.venv\Scripts\python prepare_vision.py
```

The server expects the custom weights, tokenizer and verified prompt index under `runs/english/`. If you cloned the source without those files, build an English checkpoint first. Training uses the current example generator, which has expanded since the reported run.

```powershell
.\.venv\Scripts\python train.py --corpus english --steps 2000 --out runs/english
.\.venv\Scripts\python english_chat.py runs/english
```

For general chat and the model-assisted document reader, start Ollama locally and install the configured model once with `ollama pull qwen2:7b`. The custom English checkpoint and lexical document search run independently of that service.

```powershell
.\.venv\Scripts\python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open [chat](http://127.0.0.1:8000), [document Q&A](http://127.0.0.1:8000/documents) or [image recognition](http://127.0.0.1:8000/vision). To run the regression suite and inspect raw checkpoint generations:

```powershell
.\.venv\Scripts\python -m pip install httpx==0.28.1
.\.venv\Scripts\python -m unittest -v test_rag
.\.venv\Scripts\python evaluate_english.py runs/english
```
