FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    EMB_DIR=/app/models/bge-small-zh-v1.5 \
    LLM_DIR=/app/models/Qwen2.5-1.5B-Instruct

WORKDIR /app

# CPU 版 torch，镜像小很多；有 GPU 时把基础镜像换成 nvidia/cuda 并装 cu12x 版 torch
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install fastapi "uvicorn[standard]" pydantic transformers numpy

COPY app.py ./
COPY static ./static
COPY data ./data

# 把两个模型放到 ./models 下再构建：
#   models/bge-small-zh-v1.5/       （约 95 MB）
#   models/Qwen2.5-1.5B-Instruct/   （约 3.1 GB）
COPY models ./models

EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
