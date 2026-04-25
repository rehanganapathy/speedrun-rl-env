FROM python:3.11-slim

WORKDIR /app

COPY hmne /app/hmne
RUN pip install --no-cache-dir -r /app/hmne/server/requirements.txt

EXPOSE 8000
CMD ["uvicorn", "hmne.server.app:app", "--host", "0.0.0.0", "--port", "8000"]
