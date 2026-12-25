# ECHOES API + dashboard (CPU). Models, data and the database are mounted from the host store; nothing large is baked in.
FROM python:3.10-slim
# keys are required for every request in the container: local single-user mode is for the laptop only
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 ECHOES_STORE=/store ECHOES_HOST=0.0.0.0 ECHOES_PORT=8000 ECHOES_OPEN_ACCESS=0
RUN apt-get update && apt-get install -y --no-install-recommends libsndfile1 libgomp1 curl && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
COPY echoes ./echoes
COPY apps ./apps
COPY configs ./configs
COPY migrations ./migrations
COPY alembic.ini ./
COPY data/manifests ./data/manifests
COPY data/splits ./data/splits
# read at run time: species fact sheets (Species info tab) and the limitations list served by the API
COPY data/species_info.json data/species_info_overrides.json data/taxonomy.json ./data/
COPY docs/limitations.json ./docs/
RUN useradd -m -u 10001 echoes && chown -R echoes /app
USER echoes
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD curl -fs http://localhost:8000/api/health || exit 1
CMD ["uvicorn", "echoes.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
