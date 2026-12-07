# Aiayn

Aiayn is a CPU-based AI assistant with three working interfaces. You can chat in English, ask questions about a text document and inspect the passage behind an answer, or upload a photo and see its three closest labels.

## The idea

I built Aiayn to answer three engineering questions. What can a small Transformer learn when trained from random weights? How can a reader check where a document answer came from? How can a classifier recognize an animal by its name without collecting training images for every category?

The project includes a custom English decoder, a document retrieval and citation pipeline, and a classifier built around pretrained CLIP weights. A separate pretrained Qwen2 7B model handles broader chat requests and can select evidence from documents. The distinction matters when interpreting the evaluation results below.

## Run Aiayn

**For the full app on Windows**, start Docker Desktop in Linux container mode and open PowerShell in the project folder. The build expects three local files under `runs/english/` — `best.pt`, `tokenizer.model` and `prompts.json`. Git ignores `runs/`. If you have a fresh clone, follow the Python setup and checkpoint commands below first.

```powershell
docker compose up --build -d
docker compose ps -a
```

The first build downloads the vision weights. A one-time setup container downloads the chat model into a named volume, which can take several GB and several minutes. To follow that download from a second terminal, run `docker compose logs -f model-pull`. When that service exits with code 0 and the app service is up, open one of these pages.

| Page | What to try |
|---|---|
| [Chat](http://localhost:8000/) | Select **Aiayn English only** to try the custom checkpoint or use the default mode for general questions. |
| [Document Q&A](http://localhost:8000/documents) | Upload a UTF-8 text or Markdown file and ask about a detail in it. |
| [Image recognition](http://localhost:8000/vision) | Upload a JPEG, PNG or WebP photo and inspect the three predictions. |
| [Interactive API](http://localhost:8000/docs) | Inspect request schemas and try the endpoints. |

Run `docker compose down` to stop the stack and keep the downloaded chat model. The Compose port binds to the local machine. Sharing it with other users requires a public host and URL.

### Python setup and checkpoint preparation

Use Python 3.11. Run these commands from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt -r requirements-vision.txt
```

**Only if the checkpoint artifacts are missing**, train the decoder and build its verified prompt index. The current English example generator has expanded since the measured training run, so a new checkpoint can produce different scores.

```powershell
.\.venv\Scripts\python train.py --corpus english --steps 2000 --out runs/english
.\.venv\Scripts\python english_chat.py runs/english
```

To run the Python app directly, download the pinned vision files once and start the server. This supports the custom decoder, lexical document retrieval and vision locally. General chat and the model-assisted reader also need the configured model service. Docker Compose starts that dependency automatically.

```powershell
.\.venv\Scripts\python prepare_vision.py
.\.venv\Scripts\python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

## Technical stack

| Component | Implementation |
|---|---|
| Language model | Python, PyTorch 2.5.1, SentencePiece BPE, decoder-only Transformer |
| General chat and document reader | Pretrained Qwen2 7B accessed through a local HTTP model service |
| Document retrieval | Python passage splitting, BM25 lexical ranking, phrase matching and quote validation |
| Vision | Pillow, Hugging Face Transformers, OpenAI CLIP ViT-B/32 and optional fast.ai classifier training |
| Web app | FastAPI, Pydantic, Uvicorn and three HTML/JavaScript pages |
| Packaging and testing | Docker, Docker Compose, Python unittest and FastAPI TestClient |

## How it works

### 1. English chat

The custom decoder adapts the causal attention mechanism described in [Attention Is All You Need](https://arxiv.org/abs/1706.03762). Its 481,248 trainable parameters form three blocks, with a hidden width of 96, four attention heads, a feed-forward width of 384 and a context window of 128 tokens.

1. SentencePiece learns a vocabulary from training conversations. Role and end-of-turn markers identify the speaker and reply boundaries.
2. Each token gets token and position embeddings. Each block applies layer normalization, query/key/value projections, causal self-attention, a residual connection and a GELU feed-forward network. Input and output token weights are shared.
3. Training begins with next-token prediction across conversations, then scores assistant tokens. AdamW updates the weights with gradient clipping. Validation loss selects the saved checkpoint.
4. At inference, the server normalizes familiar phrasings and looks up a prompt previously verified against the checkpoint. The decoder generates the answer one token at a time using greedy decoding. Number-recall prompts can also use a preceding turn.
5. In default chat, questions outside that coverage go to the general model with the conversation history. In English-only mode, the app reports limited coverage. The server handles standard identity questions directly.

[Decoder](decoder.py) · [English data](english_data.py) · [Training loop](train.py) · [Verified prompt index builder](english_chat.py)

### 2. Document research with evidence

The browser reads the uploaded document and sends its text and the question together. The API accepts up to 120,000 document characters and 1,000 question characters. Its research scope is the supplied document.

1. The splitter numbers passages, groups short headings with their values and preserves column names on Markdown table rows. Long lines use overlapping 48-word windows with a stride of 36.
2. The lexical retriever normalizes search terms, ranks passages with BM25 and boosts matching word order. A focused excerpt can distinguish two similar sentences in the same passage.
3. The browser requests the model-assisted reader. Short documents can supply all passages within the reader budget. For longer ones, the server selects up to eight retrieval hits and considers their neighbors within a 6,500-byte evidence budget.
4. The reader proposes passage numbers and exact quotes. The server verifies each quotation against the specified passage and restores sentence context to preserve conditions and exceptions. The result includes the supporting text for inspection.
5. A valid empty evidence list produces a no-match response. If the reader service fails or proposes malformed evidence, the independent lexical retriever can still answer. A matching quote establishes what the document says. Its relevance and the source document's accuracy still require judgment.

[Passage splitting and ranking](rag.py) · [Reader and citation validation](app.py) · [Document UI](documents.html)

### 3. Image recognition

The default classifier compares a single whole-image embedding with cached text embeddings for **178 labels**, including **161 animal categories**. It normalizes the vectors, computes similarity scores and returns the top three labels. Percentages describe the ranking within this vocabulary. An unfamiliar species can receive a similar animal's label.

The API accepts JPEG, PNG and WebP files up to 5 MiB and 12 megapixels. Pillow corrects orientation and converts to RGB. On supported CPUs the default path uses dynamic 8-bit quantization on the vision encoder's linear layers.

An optional training path extracts frozen CLIP features and uses fast.ai to train a linear head with cross-entropy. Supply at least two classes in matching `train/<label>/` and `valid/<label>/` folders and install fast.ai in the training environment. Run `python train_vision.py PATH_TO_DATASET --out runs/vision/head.pt` and set `VISION_HEAD` to that file before starting the Python server. The head stores its weights, biases and label order.

[Image inference](vision.py) · [Vision model preparation](prepare_vision.py) · [Custom head training](train_vision.py)

## Practical examples

### Five answers from the custom English checkpoint

These are actual responses from the English-only chat handler on **7 December 2026** using the saved checkpoint and its verified prompt index.

| Question | Output |
|---|---|
| What is the capital of Algeria? | Algiers. |
| Break photosynthesis down for me | Photosynthesis is the process plants use to turn light, water, and carbon dioxide into sugars, releasing oxygen. |
| What is AI? | Artificial intelligence is software that performs tasks such as recognizing patterns, understanding language, or making predictions. |
| What is gravity? | Gravity is the attraction between objects with mass. It pulls things toward Earth and keeps planets in orbit. |
| What is the capital of India? | New Delhi. |

### Investigate a document and check the answer

Save the following as `archive.txt` and upload it on the Documents page. This is the fixture used in the API regression suite.

```text
The archive opens at noon. The library opens at nine.
For garden staff, access cards are blue.
For garden access, staff should use the east entrance.
The locker code is 4817.
```

Ask **“When does the library open and what is the locker code?”** In the tested lexical path the API returns **“The library opens at nine.”** from passage **1** and **“The locker code is 4817.”** from passage **4**. You can check both facts against the upload. Asking for the library budget returns `no_match`. To reproduce the lexical path exactly, use the API request below. The browser enables the model-assisted reader and its passage selection can vary.

```powershell
$body = @{
  document = Get-Content .\archive.txt -Raw
  question = 'When does the library open and what is the locker code?'
  use_reader = $false
} | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://localhost:8000/api/documents/ask -ContentType application/json -Body $body | ConvertTo-Json -Depth 5
```

### Recognize a photo

In the animal photo check, a lion photo produced **lion** as the first match and a raccoon produced **raccoon**. A cheetah cub also ranked correctly. For an adult cheetah, the model ranked **snow leopard** first and **cheetah** second. Showing multiple candidates makes that confusion visible.

### Draft a frontend snippet in chat

Try **“Write only HTML for an accessible email input with a visible label for a signup form.”** in default chat. The general model can draft source text for you to copy into an editor. Check that its label's `for` value matches the input's `id` and that the input has `type="email"`. Building, previewing and deploying the frontend are separate steps. Chat has no live web search tool. For verifiable answers about a source, use the document workflow above.


On 7 December 2026, the general chat handler returned this HTML for that prompt. The label targets the email input and the field is required.

```html
<form>
    <label for="email-input">Email</label>
    <input type="email" id="email-input" name="email" required>
</form>
```

## Evaluation results

| Evaluation | Method and result |
|---|---|
| English training report, 3 Dec 2026 | 2,000 updates. Best validation loss **0.0705**. Held-out test loss **0.6907**, equivalent to assistant-token perplexity **1.995**. |
| Raw English generation report, 4 Dec 2026 | The evaluator bypassed prompt matching and compared complete greedy generations with references. Exact matches were **10/10** number recalls, **24/48** capitals, **5/6** other prompts, **0/10** stories and **0/29** definitions. For recall it fed the model its own first reply before the follow-up. |
| Unfamiliar questions, same report | **0/6** answers contained the expected keyword. For example, the atmospheric-pressure question expected “barometer” and produced “The Valley.” |
| API regression suite, 7 Dec 2026 | **20/20 tests passed**. Checks cover numeric answers, phrase order, tables, multipart questions, missing facts, Unicode, long documents, citation handling and chat identity. Reader-specific tests supply controlled model responses to check rejection of invented quotes and preservation of negation. |
| Animal photo check, 4 Dec 2026 | With the original vocabulary, all four animal photos ranked as cat. With the expanded vocabulary the correct label ranked first on **3/4** photos and in the top three on **4/4**. Building, flower and person still ranked first on three comparison images. |
| Earlier CPU timing check | Median warm inference fell from **350 ms to 237 ms** across 15 predictions with quantization. This measurement predates the expanded vocabulary. |

The dates for the two English reports are the saved local report dates. Low token loss measures prediction on this dataset. Exact matching can penalize a valid paraphrase or an original story. The small unseen-question check exposes the decoder's limited general knowledge. The RAG suite measures specific API behaviors, and the vision check covers three animal types. Broader accuracy, frontend code quality, live-reader accuracy and public-server throughput have no measured benchmark here.

### Reproduce the evaluations

```powershell
.\.venv\Scripts\python -m pip install httpx==0.28.1
.\.venv\Scripts\python -m unittest -v test_rag
.\.venv\Scripts\python evaluate_english.py runs/english
```

The last command regenerates `runs/english/english_eval.json` using the current generator. The training summary lives in `runs/english/metrics.json`. The saved reports describe the dataset and checkpoint used at the time. [API test cases](test_rag.py) · [Generation evaluator](evaluate_english.py)

## API and repository guide

| Endpoint | Request | Result |
|---|---|---|
| `POST /api/chat` | JSON with alternating user/assistant `messages` ending in a user turn, and an optional `engine` such as `auto` or `english` | Answer text and engine identifier |
| `POST /api/documents/ask` | JSON with `document`, `question` and optional `use_reader` | Answer, mode and source passages. Supported answers include a passage number. |
| `POST /api/vision` | Raw image bytes in the request body | Up to three label/score pairs |

[App routes](app.py) connect the chat, document and vision pages. [Compose](compose.yaml) runs the web app, model service and model download. The [Dockerfile](Dockerfile) installs CPU inference dependencies and packages the vision files and English checkpoint. Separate [prose preparation](prepare_prose.py) and [pretraining](pretrain_english.py) scripts support experiments on English prose. The checkpoint results above refer to the English instruction run.
