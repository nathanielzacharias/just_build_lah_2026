# Stateless Cloud Run runtime with Python 3.11 + ngspice + Streamlit
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080 \
    BSIMBULK_OSDI_PATH=/opt/bsimbulk/bsimbulk.osdi

RUN apt-get update && apt-get install -y --no-install-recommends \
    ngspice \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/bsimbulk

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY src ./src

RUN pip install --upgrade pip && pip install .

EXPOSE 8080

CMD ["sh", "-c", "streamlit run src/just_build_lah_2026/web/app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true --browser.gatherUsageStats=false"]
