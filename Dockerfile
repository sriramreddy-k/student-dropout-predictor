FROM python:3.12-slim

WORKDIR /app
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1 PORT=8080

COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt

COPY src ./src
COPY models ./models

# Load the model once while building, so a broken model stops the deployment
RUN python -c "from dropout.api import saved; print(saved()['name'])"

CMD ["sh", "-c", "uvicorn dropout.api:app --host 0.0.0.0 --port ${PORT}"]
