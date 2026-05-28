FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY data/ data/
COPY models/ models/
COPY backend/ backend/
COPY tests/ tests/
COPY migrations/ migrations/
COPY alembic.ini pyproject.toml ./

EXPOSE 8000

CMD alembic upgrade head && uvicorn backend.main:app --host 0.0.0.0 --port 8000
