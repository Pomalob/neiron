# CPU-образ для локального запуска MVP (ТЗ НФТ-2, НФТ-9, КП-5/КП-10).
# Сборка: docker build -t neiron-mvp .
# Запуск:  docker compose up
#
# Веса моделей (models/) включаются в образ — ТЗ НФТ-7/НФТ-10, КП-11.
# Если репозиторий клонирован без весов, entrypoint дообучает их из
# смонтированных сырых данных (tools.bootstrap) в пределах КП-5 (≤ 30 мин).
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK=True \
    FLAGS_use_mkldnn=0

WORKDIR /app

# Системные библиотеки для OpenCV и PaddleOCR
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-ocr.txt ./
# Тяжёлые CUDA-зависимости PyTorch не нужны для CPU-образа: сначала ставим
# CPU-колёса с индекса PyTorch, затем пины из requirements* (НФТ-2/НФТ-10).
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu" "torchvision==0.29.1+cpu" \
    && pip install -r requirements.txt \
    && pip install -r requirements-ocr.txt

COPY . .
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

EXPOSE 8000
ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["uvicorn", "web.app:app", "--host", "0.0.0.0", "--port", "8000"]
