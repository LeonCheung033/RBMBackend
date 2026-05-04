#!/bin/bash
echo "🧠 Starting C2 Memory Module..."
echo "================================"

cd "$(dirname "$0")"

if [ ! -d ".venv" ]; then
    echo "📦 Creating virtual environment with uv..."
    uv venv .venv --python 3.11
    echo "📦 Installing dependencies..."
    uv pip install -r backend/requirements.txt
fi

if [ ! -f backend/.env ]; then
    echo "⚠️  No .env found. Copying from .env.example..."
    cp backend/.env.example backend/.env
    echo "📝 Please edit backend/.env to add your API key"
fi

echo "🚀 Starting server on http://localhost:8000"
echo "📊 API docs: http://localhost:8000/docs"
echo "🧠 Graph UI: http://localhost:8000"
echo "================================"

source .venv/bin/activate
cd backend
python app.py
