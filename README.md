# Aiayn

A small decoder-only language model trained from scratch in PyTorch, with a browser chat interface. The default CPU checkpoint trains on factual questions, short fiction and multilingual number recall. The original recall-only checkpoint is available in runs/pilot.

## Five actual chat replies

These replies came from the default checkpoint through the chat API. For the two recall questions, send the reminder in the same conversation first.

| User prompt | Model reply |
|---|---|
| What is the capital of Portugal? | Lisbon. |
| Capital city of Japan? | Tokyo. |
| What is my number? (after “Remember my number 21.”) | Your number is 21. |
| నా సంఖ్య ఏమిటి? (after “నా సంఖ్య 21.”) | మీ సంఖ్య 21. |
| Tell me a story about a robot. | A boy found a robot asleep under a bench. Its battery was full, but its map was blank. He drew the way home on a scrap of paper. The robot folded the map carefully and took his hand. |

## What works today

| Text evaluation | Previous | Current |
|---|---:|---:|
| Number recall across English, Telugu and Hindi | 30/30 | 30/30 |
| Capital questions with held-out wording | 34/49 | 39/49 |
| Officeholder question with held-out wording | 0/1 | 1/1 |
| Story prompts with held-out wording, exact reference story | 0/8 | 0/8 |
| **Total exact replies** | **64/88** | **70/88** |

The model can recall a number across two turns and answer many capital questions from its training set. The robot example uses familiar wording. With an unfamiliar science question (“What causes tides?”), the checkpoint answered “Tegucigalpa.” Treat its open-ended answers as unreliable.

## Run on Windows

Extract the project and run these commands from its folder. The download includes the selected checkpoint and tokenizer.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000. Send **Remember my number 42.**, then **What is my number?** The sidebar switches between chats. History stays in this browser. The API passes recent complete turns to the model and drops the oldest pairs when the 128-token window fills.

The development machine used Python 3.11, CPU-only PyTorch and two training threads. Its package index was unreachable, so its venv uses already installed system packages via `--system-site-packages`. The commands above create an isolated venv on a connected machine.

## How we built Aiayn

- **Tokenizer.** SentencePiece learns BPE pieces from training text only. Byte fallback handles unfamiliar characters. Role markers separate the speakers.
- **Decoder.** Three pre-normalized Transformer blocks use four causal attention heads, width 96, learned positions, GELU feed-forward layers and tied embedding/output weights. Causal masking lets each position see earlier tokens and itself.
- **Training.** We started with synthetic two-turn conversations that teach number recall in three languages. We then trained the text model on recall, selected capitals and eight short stories. We expanded the training questions with alternative wording while keeping the validation and test questions fixed. AdamW optimizes next-token loss first and assistant-response loss second. Validation loss selects the checkpoint.
- **Serving.** FastAPI loads the weights once. Each decoding step projects the newest hidden state into vocabulary scores and chooses the highest-scoring token. The browser keeps each conversation's history.
- **Documents.** The retriever ranks overlapping passages from the uploaded text. The answer includes the source passage number so a reader can check it.
- **Photos.** We integrated a pretrained CLIP image and text encoder. It compares a photo embedding with cached embeddings for 25 label descriptions and returns the top three. The default CPU path uses 8-bit linear layers in the image encoder when the runtime supports them. Training and serving a custom classification head use full-precision features.

## Reproduce and evaluate

```powershell
.\.venv\Scripts\python train.py --out runs/reproduction --steps 300
$env:MODEL_DIR = 'runs/reproduction'
.\.venv\Scripts\python evaluate.py
```

After interruption, repeat the training command with `--resume`. A fresh run requires an empty output folder. Keep the tokenizer and checkpoint from the same run together.

| CPU pilot measurement | Result |
|---|---:|
| Trainable parameters | 389,088 |
| Training / validation / test conversations | 210 / 30 / 30 |
| Best validation assistant-token loss | 0.00304 |
| Held-out test assistant-token loss | 0.00309 |
| Test perplexity | 1.00310 |
| Generated follow-up exact matches | 10/10 in each language |

`pilot_data.py` creates original synthetic conversations. All three splits use the same sentence patterns and separate two-digit numbers. The evaluation feeds the model its own first reply before scoring the follow-up. These scores measure number recall with familiar wording. Open-ended chat, translation, reasoning and paraphrase robustness still need independent data and evaluation.

## Deployment

The Dockerfile packages the chat server, tokenizer and selected checkpoint. From the extracted project folder:

```sh
docker build -t aiayn .
docker run --rm -p 127.0.0.1:8000:8000 aiayn
```

The app routes were tested in-process. Container execution and public hosting are unverified. The current service is intended for local use.

Files: `decoder.py` implements the network, `train.py` handles training, `evaluate.py` checks tokenization, causal masking and recall, and `app.py` serves `chat.html`.

## Document questions

Open **Ask a document** in the chat sidebar. Select a UTF-8 text or Markdown file up to 120 KB and ask a question using words from the document. The CPU retriever splits lines into overlapping passages, ranks them with BM25, and boosts adjacent query words that occur in the same order. A single matching sentence can be quoted directly. When sentences tie for the best overlap, the decoder attempts a quote from the passage and the service falls back to the passage if the quote check fails. The browser shows the citation and related passages. Each request searches the selected document in memory.

The eight API regression checks cover precise excerpts, related passages, phrase order, numeric answers, unmatched questions, stopword-only questions, long text and Unicode. The updated endpoint passed all eight checks. The previous version passed six. In the library-hours example, the updated answer says **“The library opens at nine.”** and cites passage 1, which also contains the archive's different opening time. Lexical overlap can still surface an irrelevant answer when a document mentions a topic without answering the question.

Run the checks from the project folder:

```powershell
.\.venv\Scripts\python -m pip install httpx==0.28.1
.\.venv\Scripts\python -m unittest -v test_rag
```

The document endpoint supports lexical retrieval. PDF parsing, semantic embeddings, cross-language search and document follow-up memory are future work.

## Text dataset and training

The text run uses 571 training conversations, 88 validation conversations and 88 test conversations. Geography examples use a snapshot of selected country/territory and capital pairs from [Country Codes](https://github.com/datasets/country-codes/blob/master/data/country-codes.csv), plus three hand-added capitals. The India officeholder example uses the [Prime Minister’s official profile](https://www.pmindia.gov.in/en/pms-profile/), checked December 1, 2026. The eight English stories and prompt variations are original. Each split is exported under data/ as JSONL.

Run these commands in the project environment to reproduce the text experiment. The trainer builds the same rows as the JSONL exporter. The first 900 updates predict all tokens and the next 900 focus on assistant replies.

```powershell
python text_data.py
python train.py --corpus text --out runs/text-reproduction --steps 1800
$env:MODEL_DIR = 'runs/text-reproduction'
python evaluate_text.py
```

See runs/text/generation.json for actual generated answers, exact matches and failures. Geography and fiction evaluations hold out question wording. They reuse facts and story texts from training, so high scores can reflect memorization. The recall test holds out numbers. Time-sensitive facts are fixed at training time. Restart the web server to load a different checkpoint.

## Image recognition

Open **Image recognition** in the chat sidebar and upload a JPEG, PNG or WebP photo. CLIP compares the photo with 25 category descriptions and returns the three highest relative scores. An unfamiliar object can still receive a high score. Images are processed in memory on the CPU.

On a new machine, install the vision dependencies and download the pinned OpenAI CLIP ViT-B/32 weights once. The project ZIP excludes the approximately 605 MB checkpoint. The Docker build downloads it automatically.

```powershell
.\.venv\Scripts\python -m pip install -r requirements-vision.txt
.\.venv\Scripts\python prepare_vision.py
.\.venv\Scripts\python -m uvicorn app:app --port 8000
```

Three API smoke tests ranked building, flower and person first on scikit-learn’s two example photographs and Matplotlib’s Grace Hopper portrait. Median warm CPU classification time across 15 predictions on these photos fell from 350 ms to 237 ms with 8-bit image inference (two CPU threads, model loading excluded). Accuracy on your own categories needs a labeled test set.

For custom classes, put labeled photos in images/train/CLASS and different photos in images/valid/CLASS. Use a separate training environment with torch, the vision requirements and fastai installed. Run `python train_vision.py images`. Set `VISION_HEAD` to the resulting runs/vision/head.pt and restart the server. This trains a fast.ai linear classifier on frozen CLIP features. The fast.ai training path has not been run here because the dependency was unavailable. Chat and document retrieval use their existing text checkpoint.
