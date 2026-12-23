# The debate server, one image for every part (README: Running at scale). Built from the repository's root, since it
# needs bloom-debater's scythe.py (the card code) as well as debate-harness/:
#   docker build -f debate-harness/Dockerfile .        (or docker compose build, in debate-harness/)
# The command picks the part:
#   server/start.sh web      the web tier: the page and the API, under uvicorn (any number of copies)
#   server/start.sh worker   runs rounds from the queue in Redis (as many as the queue needs)
#   server/start.sh alone    all of it in one process, with its data on one disk (service.toml: Scythe teams' rounds)
#   server/start.sh setup    once per release, before the rest: the database's tables, and the bucket if asked
# No Apple-silicon voices here: rounds speak and listen through a hosted service (DEBATE_TTS / DEBATE_STT = google)
# or the demo one. Every setting and secret comes from the environment.
FROM python:3.12-slim
# ffmpeg makes recordings .m4a, a tenth the size of .wav.
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --system --create-home --uid 10001 debate
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
COPY debate-harness/requirements-server.txt ./
RUN pip install -r requirements-server.txt
COPY bloom-debater/debater/scythe.py ./scythe/scythe.py
COPY debate-harness/debate_harness ./debate_harness
COPY debate-harness/server ./server
COPY debate-harness/web ./web
COPY debate-harness/cards ./cards
RUN mkdir -p /data/runs && chown debate /data/runs && chmod +x server/start.sh
ENV DEBATE_RUN_ROUNDS=workers DEBATE_MODEL= DEBATE_PRELOAD=0 DEBATE_TTS=google DEBATE_STT=google \
    DEBATE_RUNS=/data/runs PORT=8080 SCYTHE_PY=/app/scythe/scythe.py
# start.sh drops to the user "debate" as soon as it has given that user the data disk, which hosts mount as root's.
EXPOSE 8080
CMD ["server/start.sh", "web"]
