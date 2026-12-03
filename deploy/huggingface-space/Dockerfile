# OpenSpeech Playground on a Hugging Face Docker Space (free CPU tier).
# The code comes from the public GitHub repo at a pinned commit; the weights are the
# files uploaded next to this Dockerfile in weights/.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends git libsndfile1 \
 && rm -rf /var/lib/apt/lists/*

# Hugging Face runs Spaces as uid 1000.
RUN useradd -m -u 1000 user
WORKDIR /app
RUN chown user:user /app
USER user
ENV PATH="/home/user/.local/bin:$PATH" PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8

ARG OPENSPEECH_REPO=https://github.com/isaiahagi/openspeech.git
ARG OPENSPEECH_COMMIT=90d2e6dcc8720075284df7240ca49bc7d723c29a
RUN git clone "$OPENSPEECH_REPO" /app && git checkout "$OPENSPEECH_COMMIT"

RUN pip install --no-cache-dir --user "torch>=2.6,<3" --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir --user -e . "espeakng-loader==0.2.4" "phonemizer>=3.6,<4" "psutil>=6,<9"

COPY --chown=user:user weights/openspeech-a10000.pt /app/checkpoints/space/openspeech-a10000.pt
COPY --chown=user:user weights/generator_v1 weights/config_v1.json /app/checkpoints/hifigan/
RUN printf '{"selected": "checkpoints/space/openspeech-a10000.pt"}\n' > /app/checkpoints/space/selected.json

EXPOSE 7860
CMD ["python", "-m", "playground.server", "--host", "0.0.0.0", "--port", "7860", \
     "--checkpoint-root", "/app/checkpoints", \
     "--checkpoint", "/app/checkpoints/space/openspeech-a10000.pt", \
     "--threads", "2", "--min-free-mib", "512", "--idle-unload-minutes", "15"]
