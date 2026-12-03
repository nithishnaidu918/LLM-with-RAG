FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt requirements-vision.txt ./
RUN pip install --no-cache-dir torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt -r requirements-vision.txt
COPY decoder.py app.py rag.py chat.html documents.html vision.py vision.html ./
COPY prepare_vision.py ./
RUN python prepare_vision.py
COPY runs/text/best.pt runs/text/tokenizer.model ./runs/text/
EXPOSE 8000
CMD ["python","-m","uvicorn","app:app","--host","0.0.0.0","--port","8000"]
