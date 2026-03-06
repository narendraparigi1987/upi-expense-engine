#!/usr/bin/env bash
# Start the UPI Expense Intelligence Engine (pure Python, single server)

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT/backend"

if [ ! -d ".venv" ]; then
  echo "Creating virtual environment..."
  python3 -m venv .venv
fi

source .venv/bin/activate
pip install -q -r requirements.txt

echo "Starting server at http://localhost:8000"
uvicorn main:app --reload --port 8000
