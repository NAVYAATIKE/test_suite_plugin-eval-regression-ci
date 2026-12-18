FROM python:3.11-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY plugin_requirements.txt .
RUN pip install --no-cache-dir -r plugin_requirements.txt

COPY . .

# Create src as a directory with symlink to app contents
RUN mkdir -p /app/src && \
    ln -sf /app/app /app/src/app

RUN mkdir -p logs

EXPOSE 7095

CMD ["python", "run_plugin.py"]
