from fastapi import FastAPI
from transformers import pipeline
from time import perf_counter

from app.models import SentimentRequest
from app.models import SentimentResponse

app = FastAPI(
    title="Sentiment Analysis API",
    version="1.0.0",
    description="FastAPI service using HuggingFace DistilBERT"
)

# Load once when application starts
classifier = pipeline(
    "sentiment-analysis",
    model="distilbert-base-uncased-finetuned-sst-2-english"
)


@app.get("/")
def root():
    return {
        "message": "Sentiment Analysis API",
        "docs": "/docs"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }


@app.post("/predict", response_model=SentimentResponse)
def predict(request: SentimentRequest):

    start = perf_counter()

    result = classifier(request.text)[0]

    latency = (perf_counter() - start) * 1000

    return SentimentResponse(
        label=result["label"],
        score=result["score"],
        text=request.text,
        latency_ms=round(latency, 2)
    )