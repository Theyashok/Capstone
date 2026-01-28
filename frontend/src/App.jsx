import React, { useRef, useEffect, useState, useCallback } from "react";
import axios from "axios";
import { Camera, Smile, Activity, Users, ShieldCheck, LineChart as ChartIcon, AlertCircle } from "lucide-react";
import { motion, AnimatePresence } from "framer-motion";
import { AreaChart, Area, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer } from 'recharts';
import { FaceDetector, FilesetResolver } from "@mediapipe/tasks-vision";
import "./App.css";

// Use environment variable for production, or local bridge for development
const BASE_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
const API_URL = `${BASE_URL}/analyze`;
const HEALTH_URL = `${BASE_URL}/`;

function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [results, setResults] = useState([]);
  const [localFaces, setLocalFaces] = useState([]);
  
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [status, setStatus] = useState('Initializing...');
  const [error, setError] = useState(null);
  const [history, setHistory] = useState([]);
  const [faceDetector, setFaceDetector] = useState(null);

  console.log("NeuralVision: App rendering", { status, resultsLength: results.length });

  // Use a ref for captureAndAnalyze to avoid resetting the interval
  const analysisRef = useRef(null);

  const checkHealth = async () => {
    try {
      const response = await axios.get(HEALTH_URL);
      if (response.data.status === 'healthy') {
        setStatus('System Online');
        setError(null);
      }
    } catch (err) {
      console.warn("Backend health check failed:", err.message);
      setStatus('Backend Offline');
      setError("Please ensure the Python backend is running (python main.py)");
    }
  };

  const startWebcam = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: 1280, height: 720 },
      });
      if (videoRef.current) {
        videoRef.current.srcObject = stream;
      }
    } catch (err) {
      console.error("Error accessing webcam:", err);
      setError("Webcam access denied. Please enable camera permissions.");
    }
  };

  const stopWebcam = () => {
    if (videoRef.current && videoRef.current.srcObject) {
      videoRef.current.srcObject.getTracks().forEach((track) => track.stop());
    }
  };

  const updateHistory = useCallback((emotions) => {
    setHistory(prev => {
      const entries = [...prev, {
        time: new Date().toLocaleTimeString().split(' ')[0],
        ...emotions
      }].slice(-15);
      return entries;
    });
  }, []);

  const captureAndAnalyze = useCallback(async () => {
    if (!videoRef.current || !canvasRef.current || isAnalyzing || status !== 'System Online') return;

    setIsAnalyzing(true);
    const context = canvasRef.current.getContext("2d");
    context.drawImage(videoRef.current, 0, 0, 640, 360);

    canvasRef.current.toBlob(
      async (blob) => {
        if (!blob) {
          setIsAnalyzing(false);
          return;
        }

        const formData = new FormData();
        formData.append("file", blob, "frame.jpg");

        try {
          console.log("NeuralVision: Sending frame to backend...");
          const response = await axios.post(API_URL, formData);
          console.log("NeuralVision: Backend Response:", response.data);
          
          if (response.data.results) {
            const res = response.data.results;
            setResults(res);
            if (res.length > 0) {
              updateHistory(res[0].emotion);
            }
          } else if (response.data.error) {
            console.error("Backend error:", response.data.error);
            setError(`Model Error: ${response.data.error}`);
          }
        } catch (err) {
          console.error("Inference failed:", err.message);
          setError("Network error: Backend might be slow or disconnected.");
        } finally {
          setIsAnalyzing(false);
        }
      },
      "image/jpeg",
      0.6
    );
  }, [isAnalyzing, status, updateHistory]);

  useEffect(() => {
    analysisRef.current = captureAndAnalyze;
  }, [captureAndAnalyze]);

  useEffect(() => {
    const initDetector = async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
        );
        const detector = await FaceDetector.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: `https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite`,
            delegate: "GPU"
          },
          runningMode: "VIDEO"
        });
        setFaceDetector(detector);
      } catch (err) {
        console.error("MediaPipe Init Error:", err);
      }
    };
    initDetector();
  }, []);

  useEffect(() => {
    let animationFrame;
    const runDetection = async () => {
      if (faceDetector && videoRef.current && videoRef.current.readyState >= 2) {
        const detections = faceDetector.detectForVideo(videoRef.current, performance.now()).detections;
        setLocalFaces(detections);
      }
      animationFrame = requestAnimationFrame(runDetection);
    };
    runDetection();
    return () => cancelAnimationFrame(animationFrame);
  }, [faceDetector]);

  useEffect(() => {
    checkHealth();
    startWebcam();
    
    const interval = setInterval(() => {
        if (analysisRef.current) analysisRef.current();
    }, 1500);

    return () => {
      clearInterval(interval);
      stopWebcam();
    };
  }, []);

  return (
    <div className="app-container">
      <header className="header">
        <motion.div
          initial={{ opacity: 0, y: -20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6 }}
        >
          <h1>NeuralVision AI</h1>
          <p>Real-time Emotion & Gender Classification</p>
          <div className={`status-badge ${status ? status.toLowerCase().replace(/[^a-z]/g, '-') : 'initializing'}`}>
            {status || 'Initializing...'}
          </div>
        </motion.div>
      </header>

      <main className="main-content">
        <div className="left-panel">
          <div className="webcam-container">
            <video
              ref={videoRef}
              autoPlay
              muted
              playsInline
              className="webcam-feed"
            />
            <canvas
              ref={canvasRef}
              width="640"
              height="360"
              style={{ display: "none" }}
            />

            <div className="overlay">
              {localFaces.map((face, index) => {
                const { originX, originY, width, height } = face.boundingBox;
                // MediaPipe coordinates are absolute pixels relative to the input image size
                // We show the box at 60fps using local data
                return (
                  <motion.div
                    key={`local-${index}`}
                    className="face-box"
                    animate={{
                      left: `${(originX / videoRef.current?.videoWidth) * 100}%`,
                      top: `${(originY / videoRef.current?.videoHeight) * 100}%`,
                      width: `${(width / videoRef.current?.videoWidth) * 100}%`,
                      height: `${(height / videoRef.current?.videoHeight) * 100}%`,
                    }}
                    transition={{ type: "spring", stiffness: 300, damping: 30 }}
                  >
                    {index === 0 && results[0] && (
                      <div className="face-label">
                        {results[0].dominant_emotion}
                      </div>
                    )}
                  </motion.div>
                );
              })}
            </div>

            {error && (
              <div className="error-overlay">
                <p>{error}</p>
              </div>
            )}
          </div>

          <div className="analytics-card">
            <div className="card-header">
              <ChartIcon size={20} />
              <h3>Emotion Trends</h3>
            </div>
            <div className="chart-container">
              <ResponsiveContainer width="100%" height={240}>
                <AreaChart data={history}>
                  <defs>
                    <linearGradient id="colorHappy" x1="0" y1="0" x2="0" y2="1">
                      <stop offset="5%" stopColor="#fbbf24" stopOpacity={0.3}/>
                      <stop offset="95%" stopColor="#fbbf24" stopOpacity={0}/>
                    </linearGradient>
                  </defs>
                  <XAxis dataKey="time" hide />
                  <YAxis hide domain={[0, 100]} />
                  <Tooltip 
                    contentStyle={{ backgroundColor: '#1e293b', border: 'none', borderRadius: '12px', fontSize: '12px' }}
                    itemStyle={{ padding: '2px 0' }}
                  />
                  <Area type="monotone" dataKey="happy" stroke="#fbbf24" fillOpacity={1} fill="url(#colorHappy)" strokeWidth={2} isAnimationActive={false} />
                  <Area type="monotone" dataKey="neutral" stroke="#94a3b8" fill="transparent" strokeWidth={1} isAnimationActive={false} />
                  <Area type="monotone" dataKey="sad" stroke="#60a5fa" fill="transparent" strokeWidth={1} isAnimationActive={false} />
                </AreaChart>
              </ResponsiveContainer>
            </div>
          </div>
        </div>

        <div className="stats-panel">
          <StatCard
            icon={<Smile size={20} />}
            title="Dominant Emotion"
            value={results[0]?.dominant_emotion || "Detecting..."}
            color="#818cf8"
          />
          <StatCard
            icon={<Users size={20} />}
            title="Gender"
            value={results[0]?.dominant_gender || "Detecting..."}
            color="#c084fc"
          />
          <EmotionBreakdown emotions={results[0]?.emotion} />
        </div>
      </main>

      <footer className="footer">
        <div style={{ display: "flex", alignItems: "center", gap: "8px" }}>
          <ShieldCheck size={16} />
          <span>Powered by DeepFace & FastAPI</span>
        </div>
      </footer>
    </div>
  );
}

function StatCard({ icon, title, value, color }) {
  return (
    <motion.div
      className="stat-card"
      initial={{ opacity: 0, x: 20 }}
      animate={{ opacity: 1, x: 0 }}
    >
      <div
        style={{
          display: "flex",
          alignItems: "center",
          gap: "10px",
          marginBottom: "12px",
        }}
      >
        <div style={{ color }}>{icon}</div>
        <h3>{title}</h3>
      </div>
      <div className="stat-value" style={{ color }}>
        {value.charAt(0).toUpperCase() + value.slice(1)}
      </div>
    </motion.div>
  );
}

function EmotionBreakdown({ emotions }) {
  if (!emotions) return null;

  const sortedEmotions = Object.entries(emotions)
    .sort(([, a], [, b]) => b - a)
    .slice(0, 4);

  return (
    <motion.div
      className="stat-card"
      initial={{ opacity: 0, x: 20 }}
      animate={{ opacity: 1, x: 0 }}
      transition={{ delay: 0.2 }}
    >
      <h3>Confidence Levels</h3>
      <div style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
        {sortedEmotions.map(([emotion, value]) => (
          <div key={emotion}>
            <div
              style={{
                display: "flex",
                justifyContent: "space-between",
                fontSize: "0.8rem",
                marginBottom: "4px",
              }}
            >
              <span>{emotion.toUpperCase()}</span>
              <span>{value.toFixed(1)}%</span>
            </div>
            <div className="emotion-bar">
              <motion.div
                className="emotion-progress"
                initial={{ width: 0 }}
                animate={{ width: `${value}%` }}
              />
            </div>
          </div>
        ))}
      </div>
    </motion.div>
  );
}

export default App;
