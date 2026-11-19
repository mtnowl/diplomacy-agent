# The image the bots run in (compose.yml's bots service). The code itself is mounted at /app, so an edit only
# needs `docker compose restart bots`; this image just holds Python, the dependencies and a mysql client (which
# `diplobot local setup --db-host` uses to create the bot accounts).
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends mariadb-client && rm -rf /var/lib/apt/lists/*
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
