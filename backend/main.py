import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request

from api.routes import router
from api.features import feature_router

BASE_DIR = Path(__file__).parent

app = FastAPI(
    title="UPI Expense Intelligence Engine",
    description="Upload a bank statement → get categorised spend, subscription alerts, anomaly detection, and a financial health score.",
    version="1.0.0",
)

# Serve static files (CSS, JS)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

# Include routes (handles GET / and POST /analyze)
app.include_router(router)
app.include_router(feature_router)
