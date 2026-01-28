#!/bin/bash

# NeuralVision AI - Unified Startup Script

# Kill background processes on exit
trap "kill 0" EXIT

echo "🚀 Starting NeuralVision AI..."

# 1. Start Backend
echo "📡 Starting Backend (FastAPI)..."
cd "$(dirname "$0")/backend"
source venv/bin/activate
python main.py &

# 2. Start Frontend
echo "💻 Starting Frontend (Vite)..."
cd "../frontend"
npm run dev &

# Keep script running
wait
