FROM python:3.10-slim

WORKDIR /app
COPY . .

RUN pip install --no-cache-dir \
    flask \
    sentence-transformers \
    faiss-cpu \
    numpy \
    -i https://pypi.tuna.tsinghua.edu.cn/simple

RUN python -m modules.rag --build || true

EXPOSE 7860
CMD ["python", "run.py"]