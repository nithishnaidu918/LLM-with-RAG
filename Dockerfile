FROM python:3.11-slim
RUN useradd --create-home --uid 1000 aiayn
ENV HOME=/home/aiayn HF_HOME=/home/aiayn/.cache/huggingface
WORKDIR /app
COPY requirements.txt requirements-vision.txt ./
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt -r requirements-vision.txt
COPY english_chat.py decoder.py app.py rag.py chat.html documents.html vision.py vision.html workspace.css ./
COPY prepare_vision.py ./
USER aiayn
RUN python prepare_vision.py
COPY runs/english/best.pt runs/english/tokenizer.model runs/english/prompts.json ./runs/english/
EXPOSE 8000
CMD ["python","-m","uvicorn","app:app","--host","0.0.0.0","--port","8000"]
