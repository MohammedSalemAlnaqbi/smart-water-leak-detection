FROM node:22-bookworm-slim AS frontend
WORKDIR /web
COPY dashboard/package*.json ./
RUN npm ci
COPY dashboard/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY water/ ./water/
COPY src/ ./src/
COPY data/raw/ ./data/raw/
RUN python -m water.pipeline
COPY --from=frontend /web/dist ./dashboard/dist
EXPOSE 8000
CMD ["python", "-m", "uvicorn", "water.api:app", "--host", "0.0.0.0", "--port", "8000"]
