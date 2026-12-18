FROM python:3.12-slim
WORKDIR /app
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/* && useradd -m -u 10001 lens
COPY requirements.txt .
RUN python -m pip install --no-cache-dir -r requirements.txt
COPY --chown=lens:lens lens/ lens/
RUN chown lens:lens /app
USER lens
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "lens.api:app", "--host", "0.0.0.0", "--port", "8000"]
