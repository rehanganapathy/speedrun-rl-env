FROM python:3.11-slim

# Hugging Face Spaces best practice: run as a non-root user.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR $HOME/app

COPY --chown=user requirements.txt ./
RUN pip install --user --no-cache-dir -r requirements.txt

COPY --chown=user hmne ./hmne

EXPOSE 8000
CMD ["uvicorn", "hmne.server.app:app", "--host", "0.0.0.0", "--port", "8000"]
