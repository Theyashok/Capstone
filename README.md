# DeepMood: A Multi-Modal Behavioral Biomarker & Wellness Monitoring Suite 🧬

## Abstract
DeepMood is a clinical-grade behavioral intelligence platform designed to quantify human cognitive and emotional states through multi-modal sensor fusion. By integrating high-frequency computer vision (CV) and real-time digital signal processing (DSP) of acoustic data, DeepMood provides a high-fidelity monitoring environment for analyzing stress, fatigue, attention, and emotional equilibrium. The system is designed to bridge the gap between raw biometric data and actionable clinical insights for student wellness, professional performance, and long-term burnout prevention.

---

## 🔬 Core Methodologies & Technologies

### 1. Visual Behavioral Analytics (Computer Vision)
DeepMood utilizes the **MediaPipe Face Mesh (478-point 3D Landmarks)** with iris refinement to extract precise geometric biometrics:
-   **Ocular Dynamics (EAR)**: Eye Aspect Ratio tracking for blink frequency and drowsiness detection.
-   **Mouth Kinematics (MAR)**: Mouth Aspect Ratio for yawn frequency and oral-facial tension gauging.
-   **3D Head Pose Estimation**: Real-time calculation of Yaw, Pitch, and Roll to determine gaze focus and distraction intervals.
-   **Facial Emotion Recognition (FER)**: Backend analysis powered by **DeepFace (VGG-Face/RetinaFace)**, translating micro-expressions into categorical emotional probabilities.

### 2. Acoustic Telemetry (Speech Signal Processing)
Real-time vocal diagnostic engine utilizing the **Web Audio API** for spectral analysis:
-   **Fundamental Frequency ($F_0$)**: Tracking vocal pitch variance.
-   **Vocal Jitter**: Measuring the cycle-to-cycle variation of fundamental frequency (vocal cord stability).
-   **Vocal Shimmer**: Quantifying the variability in amplitude/loudness peaks.
-   **Tempo & Prosody**: Speech rate (WPM) and pause detection as indicators of cognitive processing speed and anxiety.

### 3. Heuristic Fusion Engine (Unified Wellness Metrics)
The system employs a weighted "Biometric Fusion" model to calculate composite health indicators:
-   **Zen Level (Productivity Index)**: A composite of positive emotional valence (40%), focal attention (40%), and sustained eye contact (20%).
-   **Stress Index (Autonomic Arousal)**: A synchronized analysis of facial tension (40%), vocal jitter (40%), and behavioral hesitations (20%).
-   **Fatigue Tracking**: A longitudinal model accounting for sleepiness indicators, yawn frequency, and stress-induced biological drain.
-   **Burnout Prediction**: A heuristic model that analyzes state decay over extended session durations.

---

## 🛠️ Technical Architecture

### Tech Stack
-   **Frontend**: React 18 (Vite), Framer Motion (Real-time HUD Animations), Recharts (Biometric Trend Analysis).
-   **Backend**: FastAPI (Python), Uvicorn (Asynchronous Processing).
-   **AI Core**: DeepFace, Google MediaPipe, OpenAI GPT-4o-mini (Clinical Insight Generation).
-   **DSP**: Web Audio API (Fast Fourier Transforms & Zero-Crossing Analysis).

### Data Flow
1.  **Ingestion**: 60fps video stream + 44.1kHz audio stream.
2.  **Edge Processing**: Geometric biometric extraction (MediaPipe) and DSP (Pitch/Jitter) on the client side.
3.  **Cloud Analysis**: Deep Learning FER and Demographic analysis on the Python backend.
4.  **Synthetic Reasoning**: GPT-4o-mini synthesizes longitudinal trends into clinical observations for the Counselor Dashboard.

---

## 📊 Feature Suite

-   **Cyber-Detective HUD**: A high-contrast holographic interface for real-time clinical monitoring.
-   **Vocal Stress Analysis (VSA)**: Professional-grade speech telemetry panel.
-   **Counselor Dashboard**: Aggregated data visualization for therapist review, including SOS event logs and attention heatmaps.
-   **AI Buddy Companion**: An empathetic chatbot with "Emotion-Mirroring" logic that adapts its tone based on the user's live profile.
-   **Media Lab**: Batch-process clinical documents (Images, PDFs, CSVs) for retrospective analysis.
-   **Geographic Support Finder**: Vector-based search for nearest psychologists and psychiatrists with integrated crisis resource matching.

---

## 📥 Installation

### 1. Requirements
-   Python 3.9+
-   Node.js 18+
-   OpenAI API Key (for Clinical Insights & Chat)

### 2. Setup
```bash
# Clone the repository
git clone https://github.com/your-repo/deepmood.git

# Backend Setup
cd backend
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python main.py

# Frontend Setup
cd ../frontend
npm install
npm run dev
```

---

## 🔬 Academic Citation
If you utilize this framework for academic research or clinical studies, please use the following suggested citation:

> *DeepMood: Multi-Modal Behavioral Biomarker Fusion for Real-Time Stress and Emotional Equilibrium Analysis (2024). Technical Report on Automated Psychological Telemetry.*

## 🔮 Future Clinical Directions
- **Galvanic Skin Response (GSR) Integration**: Fusing skin conductance via IoT for triple-modal stress mapping.
- **Micro-Saccade Analysis**: Utilizing high-frequency eye trackers to detect early-stage ADHD or focused exhaustion.
- **Predictive Crisis Awareness**: Moving from detection to "Prediction" using LSTM/Transformer models on longitudinal session history.

---

## 📜 Research & Licensing
This project is licensed under the MIT License. Developed for research into **Human-Computer Interaction (HCI)** and **Automated Psychological Telemetry**. 

**Disclaimer**: This tool is for informational and research purposes only and is not a substitute for professional clinical diagnosis.
