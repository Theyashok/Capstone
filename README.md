# NeuralVision AI - Face Classification

A modern real-time face classification system that detects emotions and gender using DeepFace, FastAPI, and React.

## Features

- **Real-time Detection**: Simultaneous emotion and gender classification via webcam.
- **Premium UI**: Glassmorphic design with smooth animations.
- **Dual Mode**: Choose between a modern Web UI and a standalone OpenCV demo.

## Getting Started

### 1. Backend Setup

```bash
cd backend
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py
```

### 2. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```

### 3. Standalone Demo

```bash
cd backend
python demo.py
```

## Tech Stack

- **AI/ML**: TensorFlow, DeepFace, OpenCV
- **Backend**: FastAPI, Uvicorn
- **Frontend**: React, Vite, Framer Motion, Tailwind (custom Vanilla CSS)
- **Icons**: Lucide React
