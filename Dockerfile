# Stage 1: Compile Berkeley BSIM-BULK 107.2+ Verilog-A via OpenVAF into bsimbulk.osdi
FROM debian:bookworm-slim AS osdi-builder

ARG OPENVAF_VERSION=23.5.0
ARG BSIMBULK_REF=v107.2.0

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    git \
    tar \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build

RUN curl -fsSL "https://openva.fra1.cdn.digitaloceanspaces.com/openvaf_${OPENVAF_VERSION}_linux_amd64.tar.gz" \
    | tar -xz -C /usr/local/bin \
    && chmod +x /usr/local/bin/openvaf

RUN git clone --depth 1 --branch "${BSIMBULK_REF}" https://github.com/berkeley-bsim/BSIM-BULK.git /build/BSIM-BULK \
    || git clone --depth 1 https://github.com/berkeley-bsim/BSIM-BULK.git /build/BSIM-BULK

RUN mkdir -p /opt/bsimbulk \
    && openvaf /build/BSIM-BULK/code/bsimbulk.va -o /opt/bsimbulk/bsimbulk.osdi

# Stage 2: Stateless Cloud Run runtime with Python 3.11 + ngspice (>=40) + bsimbulk.osdi
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8080 \
    BSIMBULK_OSDI_PATH=/opt/bsimbulk/bsimbulk.osdi

RUN apt-get update && apt-get install -y --no-install-recommends \
    ngspice \
    && rm -rf /var/lib/apt/lists/*

COPY --from=osdi-builder /opt/bsimbulk/bsimbulk.osdi /opt/bsimbulk/bsimbulk.osdi

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --upgrade pip && pip install .

EXPOSE 8080

CMD ["sh", "-c", "streamlit run src/just_build_lah_2026/web/app.py --server.port=${PORT} --server.address=0.0.0.0 --server.headless=true --browser.gatherUsageStats=false"]
