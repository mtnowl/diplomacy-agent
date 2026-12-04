# The image the bots run in (compose.yml's bots service). The code itself is mounted at /app, so an edit only
# needs `docker compose restart bots`; this image just holds Python, the dependencies, a mysql client (which
# `diplobot local setup --db-host` uses to create the bot accounts) and Claude Code (for models with
# provider = "claude-code", signed in with the oauth_token in keys.toml).
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends mariadb-client curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN curl -fsSL https://claude.ai/install.sh | bash \
    && cp -L /root/.local/bin/claude /usr/local/bin/claude && rm -rf /root/.local /root/.claude*
ENV DISABLE_AUTOUPDATER=1
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /app
