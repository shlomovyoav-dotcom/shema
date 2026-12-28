# The hub only: no audio, no Claude, nothing but the lessons people send. Build from the repository's root:
#   docker build -f hub/Dockerfile -t shema-hub .
FROM python:3.13-slim
WORKDIR /srv
COPY hub/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY shema/__init__.py shema/
COPY shema/shared shema/shared
ENV SHEMA_SHARED_DIR=/data OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
CMD ["python", "-m", "shema.shared.hub", "--host", "0.0.0.0"]
