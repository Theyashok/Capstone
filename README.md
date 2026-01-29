# DeepMood - Bio-Intelligence & Emotion Analytics 🧬

DeepMood is a high-performance, real-time facial analysis suite that combines deep emotional intelligence with a professional "Cyber-Detective" interface. Built for high-stakes biometric monitoring, it provides instant insights into emotional states, demographics, and mental well-being.

## 🚀 Key Features

- **Cyber-Detective HUD**: A high-tech sci-fi interface featuring:
  - **Neural Face Mesh**: Real-time white vector mapping of facial geometry.
  - **Dynamic Emotion Box**: Reactive bounding box that changes color based on dominant mood.
  - **Biometric Telemetry**: Live tracking of head rotation (`ROT_Y`), signal strength (`SIG_STR`), and system ticks.
  - **Iris Scanning**: Orbital radar rings that lock onto ocular movement.
  - **Biometric Tags**: Forensic-style labels pinning key facial features in 2D space.
- **Media Intelligence Lab**: Batch analyze clinical data from Images, PDFs, and CSV documents.
- **Wellness Mode**: Monitor mental state using "Zen Levels" and "Stress Index" calculations.
- **Demographic Analysis**: Real-time age estimation and gender classification.
- **Privacy & Safety**: Built-in Privacy Blur mode and local processing focus.

## 🛠️ Tech Stack

- **AI/ML**: MediaPipe (Task-Vision Face Mesh), DeepFace (VGG-Face, Emotion, Age, Gender), TensorFlow, OpenCV.
- **Backend API**: FastAPI (Python), Uvicorn, PyMuPDF (Document analysis).
- **Frontend Engine**: React 18, Vite, Framer Motion (Animations), Recharts (Analytics).
- **Icons & UI**: Lucide React, Custom Vanilla CSS Glassmorphism.

## 📥 Getting Started

### Quick Start (Unified)

Run the following at the project root to launch both servers simultaneously:

```bash
chmod +x start.sh
./start.sh
```

### Manual Individual Setup

#### 1. Backend (Python 3.9+)

```bash
cd backend
python -m venv venv
source venv/bin/activate  # Mac/Linux
venv\Scripts\activate     # Windows
pip install -r requirements.txt
python main.py
```

#### 2. Frontend (Node.js)

```bash
cd frontend
npm install
npm run dev
```

## 📊 Telemetry Guide

- **ROT_Y**: Horizontal head rotation tracking.
- **SIG_STR**: Signal strength based on distance/depth (Z-axis).
- **SCAN_TICK**: High-frequency system processing clock.
- **ID Label**: Unique session ID generated from demographic data.

## 📜 License

MIT License - Created for Advanced Biometric Lab Research.
