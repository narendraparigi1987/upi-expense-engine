import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.requests import Request

from api.routes import router
from api.features import feature_router
from engine.session_store import init_db

BASE_DIR = Path(__file__).parent


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialise SQLite session DB on startup
    try:
        await init_db()
    except Exception:
        pass  # aiosqlite optional — app works without persistent sessions
    yield


app = FastAPI(
    title="UPI Expense Intelligence Engine",
    description="Upload a bank statement → get categorised spend, subscription alerts, anomaly detection, and a financial health score.",
    version="2.0.0",
    lifespan=lifespan,
)

# Serve static files (CSS, JS)
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")

# Include routes (handles GET / and POST /analyze)
app.include_router(router)
app.include_router(feature_router)
