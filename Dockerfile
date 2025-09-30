# Dockerfile
FROM python:3.10

WORKDIR /app

COPY requirements.txt .

# Install system dependencies and Python packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libsqlite3-dev \
    git \
    g++ \
    libpq-dev \
    && pip install --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt \
    && apt-get purge -y --auto-remove build-essential git g++ libpq-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Create directories for uploads and cache
RUN mkdir -p /app/uploads /app/cache \
    && chmod -R 777 /app/uploads /app/cache

# Set environment variables for cache
ENV HOME=/app
ENV HF_HOME=/app/cache/huggingface
ENV TRANSFORMERS_CACHE=/app/cache/huggingface

COPY app.py .

# Expose port for Hugging Face Spaces
EXPOSE 7860

CMD ["streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0", "--server.enableCORS=false", "--server.enableXsrfProtection=false"]