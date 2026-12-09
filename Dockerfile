# Serves the API with the committed model. No data or training inside the image.
#   docker build -t csa .
#   docker run -p 8000:8000 csa
FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY csa/ csa/
COPY api/ api/
COPY models/sentiment_tfidf.joblib models/

RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
