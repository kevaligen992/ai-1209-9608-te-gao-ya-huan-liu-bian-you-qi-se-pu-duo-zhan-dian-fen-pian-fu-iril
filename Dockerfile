FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY config ./config
COPY docs ./docs
COPY src ./src
COPY tests ./tests

EXPOSE 8000

CMD ["python3", "-m", "hvdc_dga_fusion.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
