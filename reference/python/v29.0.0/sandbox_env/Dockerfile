# NeuroMod v29.0.0 — Hardened Live Execution Sandbox Container
# Run with:
#   docker build -t neuromod-sandbox:v29 -f sandbox_env/Dockerfile .
#   docker run --rm --network=none --read-only --cap-drop=ALL \
#     --security-opt=no-new-privileges --memory=256m --cpus=0.5 \
#     --pids-limit=64 --tmpfs /tmp:rw,noexec,nosuid,size=32m \
#     -v "$(pwd)/candidate.py:/sandbox/candidate.py:ro" \
#     neuromod-sandbox:v29 /sandbox/candidate.py

FROM python:3.11-slim

RUN useradd --create-home --shell /usr/sbin/nologin --uid 10001 sandboxuser \
    && mkdir -p /sandbox \
    && chown -R sandboxuser:sandboxuser /sandbox

WORKDIR /sandbox
USER sandboxuser

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONNOUSERSITE=1

ENTRYPOINT ["python3", "-I"]
