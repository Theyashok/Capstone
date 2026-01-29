import React, { useRef, useEffect, useState, useCallback } from "react";
import axios from "axios";
import { Camera, Smile, Users, ShieldCheck, Download, EyeOff, Eye, Volume2, VolumeX, Brain, Zap, Upload, FileText, Loader2, Calendar, LineChart as ChartIcon } from "lucide-react";
import { motion, AnimatePresence } from "framer-motion";
import { AreaChart, Area, XAxis, YAxis, Tooltip, ResponsiveContainer } from 'recharts';
import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";
import "./App.css";

// Use environment variable for production, or local bridge for development
const BASE_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
const API_URL = `${BASE_URL}/analyze`;
const HEALTH_URL = `${BASE_URL}/`;

const MOOD_COLORS = {
  happy: { primary: "#fbbf24", glow: "rgba(251, 191, 36, 0.4)", bg: "rgba(251, 191, 36, 0.05)" },
  sad: { primary: "#60a5fa", glow: "rgba(96, 165, 250, 0.4)", bg: "rgba(96, 165, 250, 0.05)" },
  angry: { primary: "#ef4444", glow: "rgba(239, 68, 68, 0.4)", bg: "rgba(239, 68, 68, 0.05)" },
  neutral: { primary: "#94a3b8", glow: "rgba(148, 163, 184, 0.4)", bg: "rgba(15, 23, 42, 0.9)" },
  surprise: { primary: "#f472b6", glow: "rgba(244, 114, 182, 0.4)", bg: "rgba(244, 114, 182, 0.05)" },
  fear: { primary: "#a855f7", glow: "rgba(168, 85, 247, 0.4)", bg: "rgba(168, 85, 247, 0.05)" },
};

export default function App() {
  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const [results, setResults] = useState([]);
  const [isAnalyzing, setIsAnalyzing] = useState(false);
  const [selectedFaceIndex, setSelectedFaceIndex] = useState(0);
  const [status, setStatus] = useState('Initializing...');
  const [error, setError] = useState(null);
  const [history, setHistory] = useState([]);
  const [fullHistory, setFullHistory] = useState([]);
  const [faceDetector, setFaceDetector] = useState(null);
  const [isModelLoading, setIsModelLoading] = useState(false);
  const [privacyMode, setPrivacyMode] = useState(false);
  const [voiceEnabled, setVoiceEnabled] = useState(false);
  const [wellnessMode, setWellnessMode] = useState(false);
  const [isMediaLab, setIsMediaLab] = useState(false);
  const [mediaResults, setMediaResults] = useState(null);
  const [isUploading, setIsUploading] = useState(false);
  const [cyborgMode] = useState(true);
  const [faceLandmarks, setFaceLandmarks] = useState(null);
  const lastSpokenRef = useRef({ emotion: '', time: 0 });
  const meshCanvasRef = useRef(null);

  const exportToCSV = () => {
    if (fullHistory.length === 0) return;

    const headers = ["Timestamp", "Dominant Emotion", "Gender", "Age", "Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral"];
    const csvContent = [
      headers.join(","),
      ...fullHistory.map(row => [
        row.timestamp,
        row.dominant_emotion,
        row.gender,
        row.age,
        row.emotions.angry,
        row.emotions.disgust,
        row.emotions.fear,
        row.emotions.happy,
        row.emotions.sad,
        row.emotions.surprise,
        row.emotions.neutral
      ].join(","))
    ].join("\n");

    const blob = new Blob([csvContent], { type: 'text/csv;charset=utf-8;' });
    const link = document.createElement("a");
    const url = URL.createObjectURL(blob);
    link.setAttribute("href", url);
    link.setAttribute("download", `neuralvision_session_${new Date().toISOString()}.csv`);
    link.style.visibility = 'hidden';
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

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
    } catch (e) {
      console.warn("Backend health check failed:", e.message);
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
    } catch (e) {
      console.error("Error accessing webcam:", e);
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
  
  const handleFileUpload = async (event) => {
    const file = event.target.files[0];
    if (!file) return;

    setIsUploading(true);
    setStatus('Processing File...');
    setError(null);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await axios.post(`${BASE_URL}/analyze-document`, formData);
      if (response.data.results) {
        setMediaResults(response.data);
        setStatus('Analysis Complete');
      } else if (response.data.error) {
        setError(response.data.error);
      }
    } catch {
      setError("Failed to process file. Make sure backend is running.");
    } finally {
      setIsUploading(false);
    }
  };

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
          
          // Set a timeout to detect if the model is being downloaded/loaded
          const loadingTimeout = setTimeout(() => {
            setIsModelLoading(true);
            setStatus('Loading Models...');
          }, 2000);

          const response = await axios.post(API_URL, formData);
          clearTimeout(loadingTimeout);
          setIsModelLoading(false);
          setStatus('System Online');
          
          console.log("NeuralVision: Backend Response:", response.data);
          
          if (response.data.results) {
            const res = response.data.results;
            setResults(res);
            
            // Auto-reset selection if the face is no longer there
            if (selectedFaceIndex >= res.length) {
              setSelectedFaceIndex(0);
            }

            if (res.length > 0) {
              updateHistory(res[0].emotion);
              // Save to full session history
              setFullHistory(prev => [...prev, {
                timestamp: new Date().toLocaleTimeString(),
                dominant_emotion: res[0].dominant_emotion,
                gender: res[0].dominant_gender,
                age: Math.round(res[0].age),
                emotions: res[0].emotion
              }]);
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
  }, [isAnalyzing, status, updateHistory, selectedFaceIndex]);

  useEffect(() => {
    analysisRef.current = captureAndAnalyze;
  }, [captureAndAnalyze]);

  useEffect(() => {
    const initDetector = async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
        );
        const landmarker = await FaceLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task`,
            delegate: "GPU"
          },
          runningMode: "VIDEO",
          numFaces: 1
        });
        setFaceDetector(landmarker);
      } catch (e) {
        console.error("MediaPipe Init Error:", e);
      }
    };
    initDetector();
  }, []);



  useEffect(() => {
    let animationFrame;
    const runDetection = async () => {
      if (faceDetector && videoRef.current && videoRef.current.readyState >= 2) {
        const result = faceDetector.detectForVideo(videoRef.current, performance.now());
        if (result.faceLandmarks?.[0]) {
          setFaceLandmarks(result.faceLandmarks[0]);
        } else {
          setFaceLandmarks(null);
        }
      }
      animationFrame = requestAnimationFrame(runDetection);
    };
    runDetection();
    return () => cancelAnimationFrame(animationFrame);
  }, [faceDetector]);

  // Drawing the Sci-fi Overlay
  useEffect(() => {
    if (!cyborgMode || !faceLandmarks || !meshCanvasRef.current || !videoRef.current) return;
    
    const canvas = meshCanvasRef.current;
    const ctx = canvas.getContext('2d');
    const video = videoRef.current;
    const dominant = results[0]?.dominant_emotion || 'neutral';
    const emotionColor = MOOD_COLORS[dominant]?.primary || '#00f2ff';

    // Match canvas size to video display size
    canvas.width = video.clientWidth;
    canvas.height = video.clientHeight;

    ctx.clearRect(0, 0, canvas.width, canvas.height);
    
    if (faceLandmarks) {
      const points = faceLandmarks;
      
      // Calculate Bounding Box
      const xs = points.map(p => p.x * canvas.width);
      const ys = points.map(p => p.y * canvas.height);
      const minX = Math.min(...xs);
      const maxX = Math.max(...xs);
      const minY = Math.min(...ys);
      const maxY = Math.max(...ys);
      const padding = 20;

      // Draw Emotion Box
      ctx.strokeStyle = emotionColor;
      ctx.lineWidth = 2;
      ctx.shadowBlur = 15;
      ctx.shadowColor = emotionColor;
      
      // Draw a sleek sci-fi box with broken corners
      const cornerSize = 15;
      ctx.beginPath();
      // Top Left
      ctx.moveTo(minX - padding + cornerSize, minY - padding); ctx.lineTo(minX - padding, minY - padding); ctx.lineTo(minX - padding, minY - padding + cornerSize);
      // Top Right
      ctx.moveTo(maxX + padding - cornerSize, minY - padding); ctx.lineTo(maxX + padding, minY - padding); ctx.lineTo(maxX + padding, minY - padding + cornerSize);
      // Bottom Left
      ctx.moveTo(minX - padding + cornerSize, maxY + padding); ctx.lineTo(minX - padding, maxY + padding); ctx.lineTo(minX - padding, maxY + padding - cornerSize);
      // Bottom Right
      ctx.moveTo(maxX + padding - cornerSize, maxY + padding); ctx.lineTo(maxX + padding, maxY + padding); ctx.lineTo(maxX + padding, maxY + padding - cornerSize);
      ctx.stroke();

      // 3. Draw Advanced Biometric Tags (Telemetery)
      const features = [
        { name: 'EYE_L', idx: 159, side: -1 },
        { name: 'EYE_R', idx: 386, side: 1 },
        { name: 'LIP_U', idx: 13, side: -1 },
        { name: 'CHEEK_L', idx: 205, side: -1 },
        { name: 'CHEEK_R', idx: 425, side: 1 }
      ];

      ctx.setLineDash([]);
      features.forEach(feat => {
        const p = points[feat.idx];
        const x = p.x * canvas.width;
        const y = p.y * canvas.height;
        const labelX = feat.side === -1 ? minX - padding - 40 : maxX + padding + 40;
        
        ctx.strokeStyle = 'rgba(255, 255, 255, 0.4)';
        ctx.beginPath();
        ctx.moveTo(x, y);
        ctx.lineTo(labelX, y);
        ctx.stroke();
        
        ctx.fillStyle = emotionColor;
        ctx.font = '8px monospace';
        ctx.fillText(feat.name, labelX + (feat.side === -1 ? -30 : 5), y + 3);
        // Draw a small square pin instead of a circle
        ctx.fillRect(labelX - 2, y - 2, 4, 4);
      });

      // Iris Scanning Rings (Keep as requested)
      const leftEye = points[159];
      const rightEye = points[386];
      ctx.setLineDash([2, 2]);
      [leftEye, rightEye].forEach(eye => {
        const ex = eye.x * canvas.width;
        const ey = eye.y * canvas.height;
        ctx.strokeStyle = 'rgba(0, 242, 255, 0.5)';
        ctx.beginPath();
        // Draw an oval instead of a circle
        ctx.ellipse(ex, ey, 16, 10, 0, 0, 2 * Math.PI);
        ctx.stroke();
      });
      ctx.setLineDash([]);

      // 4. White Mesh Pattern (Enhanced with Triangle Fills)
      ctx.strokeStyle = 'rgba(255, 255, 255, 0.4)';
      ctx.fillStyle = 'rgba(255, 255, 255, 0.05)';
      ctx.lineWidth = 0.5;
      
      const drawMesh = (indices, close = false, fill = false) => {
        ctx.beginPath();
        indices.forEach((idx, i) => {
          const p = points[idx];
          const x = p.x * canvas.width;
          const y = p.y * canvas.height;
          if (i === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        if (close) ctx.closePath();
        if (fill) ctx.fill();
        ctx.stroke();
      };

      // Connections
      drawMesh([10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109, 10], true, true);
      drawMesh([33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246, 33], true);
      drawMesh([263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466, 263], true);
      drawMesh([61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 61], true);
      drawMesh([168, 6, 197, 195, 5, 4, 1, 19, 94, 2, 98]);

      // Status Labels
      ctx.fillStyle = emotionColor;
      ctx.font = 'bold 12px monospace';
      ctx.fillText(dominant.toUpperCase(), minX - padding, minY - padding - 10);
      
      ctx.fillStyle = '#ffffff';
      ctx.font = '9px monospace';
      const scanTime = new Date().getTime().toString().slice(-6);
      ctx.fillText(`ID: DEEP-MOOD-${Math.floor(results[0]?.age || 0)}`, minX - padding, maxY + padding + 20);
      ctx.fillText(`SIG_STR: ${((1 - (points[1].z + 0.1)) * 100).toFixed(1)}%`, minX - padding, maxY + padding + 32);
      ctx.fillText(`ROT_Y: ${(points[1].x - 0.5).toFixed(2)}`, maxX + padding - 40, minY - padding - 10);
      ctx.fillText(`SCAN_TICK: ${scanTime}`, maxX + padding - 60, maxY + padding + 20);
    }
  }, [faceLandmarks, cyborgMode, results]);

  useEffect(() => {
    const dominant = results[0]?.dominant_emotion || 'neutral';
    const colors = MOOD_COLORS[dominant] || MOOD_COLORS.neutral;
    
    document.documentElement.style.setProperty('--primary', colors.primary);
    document.documentElement.style.setProperty('--primary-glow', colors.glow);
    document.documentElement.style.setProperty('--bg-glow', colors.bg);

    // Voice Feedback Logic
    if (voiceEnabled && results[0]) {
      const now = Date.now();
      const throttleTime = 8000; // Speak every 8 seconds if emotion is the same
      const confidence = results[0].emotion[dominant];
      
      if (dominant !== lastSpokenRef.current.emotion || (now - lastSpokenRef.current.time) > throttleTime) {
        if (confidence > 50) { // Only speak if confident
          const utterance = new SpeechSynthesisUtterance(`You seem ${Math.round(confidence)}% ${dominant} today.`);
          utterance.rate = 0.9;
          window.speechSynthesis.cancel(); // Stop any current speech
          window.speechSynthesis.speak(utterance);
          lastSpokenRef.current = { emotion: dominant, time: now };
        }
      }
    }
  }, [results, voiceEnabled]);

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
           className="header-centered"
         >
          <h1>DeepMood</h1>
          <div className="header-controls">
            <button 
              className={`nav-btn ${isMediaLab ? 'active' : ''}`}
              onClick={() => {
                if (!isMediaLab) stopWebcam(); else startWebcam();
                setIsMediaLab(!isMediaLab);
              }}
            >
              {isMediaLab ? <Camera size={18} /> : <Upload size={18} />}
              {isMediaLab ? "Live Mode" : "Media Lab"}
            </button>
            <div className={`status-badge ${status ? status.toLowerCase().replace(/[^a-z]/g, '-') : 'initializing'}`}>
              {isModelLoading ? "📡 Loading Models..." : (status || 'Initializing...')}
            </div>
          </div>
         </motion.div>
      </header>

      <main className="main-content">
        <div className="left-panel">
          {isMediaLab ? (
            <div className="media-lab-container">
              <div className="upload-zone">
                <Upload size={48} className="upload-icon" />
                <h2>Media Intelligence Lab</h2>
                <p>Upload Images, PDFs, or CSVs for deep emotional scanning</p>
                <input 
                  type="file" 
                  id="file-upload" 
                  onChange={handleFileUpload} 
                  accept=".jpg,.jpeg,.png,.pdf,.csv"
                  hidden
                />
                <label htmlFor="file-upload" className="upload-button">
                  {isUploading ? <Loader2 className="animate-spin" /> : "Select Document"}
                </label>
              </div>

              {mediaResults && (
                <motion.div 
                  initial={{ opacity: 0, y: 20 }}
                  animate={{ opacity: 1, y: 0 }}
                  className="media-report-card"
                >
                  <div className="report-header">
                    <FileText size={20} />
                    <h3>Document Analysis Report</h3>
                  </div>
                  <div className="report-stats">
                    <div className="report-stat-item">
                      <span className="label">File Name</span>
                      <span className="value">{mediaResults.filename}</span>
                    </div>
                    <div className="report-stat-item">
                      <span className="label">Faces Detected</span>
                      <span className="value">{mediaResults.count}</span>
                    </div>
                  </div>
                  
                  <div className="results-scroll-area">
                    {mediaResults.results.map((res, i) => (
                      <div key={i} className="media-result-row">
                        <span>Page {res.page}</span>
                        <span className="emotion-pill" style={{ background: MOOD_COLORS[res.dominant_emotion]?.bg }}>
                          {res.dominant_emotion}
                        </span>
                        <span>{Math.round(res.age)}y</span>
                        <span>{res.dominant_gender}</span>
                      </div>
                    ))}
                  </div>
                </motion.div>
              )}
            </div>
          ) : (
            <>
              <div className="webcam-container">
            <video
              ref={videoRef}
              autoPlay
              muted
              playsInline
              className={`webcam-feed ${privacyMode ? 'privacy-blur' : ''}`}
            />
             <canvas
              ref={canvasRef}
              width="640"
              height="360"
              style={{ display: "none" }}
            />

            <canvas
              ref={meshCanvasRef}
              className="cyborg-overlay"
            />

            <div className="webcam-controls">

              <button 
                className={`control-btn ${wellnessMode ? 'active' : ''}`}
                onClick={() => setWellnessMode(!wellnessMode)}
                title={wellnessMode ? "Switch to Analytics Mode" : "Switch to Wellness Mode"}
                style={{ marginRight: '10px' }}
              >
                {wellnessMode ? <Brain size={18} /> : <Zap size={18} />}
                {wellnessMode ? "Wellness" : "Analytics"}
              </button>
              <button 
                className={`control-btn ${voiceEnabled ? 'active' : ''}`}
                onClick={() => setVoiceEnabled(!voiceEnabled)}
                title={voiceEnabled ? "Disable Voice Feedback" : "Enable Voice Feedback"}
                style={{ marginRight: '10px' }}
              >
                {voiceEnabled ? <Volume2 size={18} /> : <VolumeX size={18} />}
                Voice
              </button>
              <button 
                className={`control-btn ${privacyMode ? 'active' : ''}`}
                onClick={() => setPrivacyMode(!privacyMode)}
                title={privacyMode ? "Disable Privacy Mode" : "Enable Privacy Mode"}
              >
                {privacyMode ? <Eye size={18} /> : <EyeOff size={18} />}
                {privacyMode ? "Show Feed" : "Privacy Blur"}
              </button>
            </div>

            <div className="overlay">
              {/* Overlays like face boxes can be added here if needed */}
            </div>

            {error && (
              <div className="error-overlay">
                <p>{error}</p>
              </div>
            )}
          </div>

          <div className="analytics-card">
            <div className="card-header" style={{ justifyContent: 'space-between', width: '100%' }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: '12px' }}>
                <ChartIcon size={20} />
                <h3>Emotion Trends</h3>
              </div>
              <button 
                onClick={exportToCSV}
                className="export-button"
                disabled={fullHistory.length === 0}
              >
                <Download size={16} />
                Export Session
              </button>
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
        </>
      )}
    </div>

        <div className="stats-panel">
          {wellnessMode ? (
            <div className="wellness-stats">
              <StatCard
                icon={<Brain size={20} />}
                title="Zen Level"
                value={`${Math.round((results[selectedFaceIndex]?.emotion?.happy || 0) + (results[selectedFaceIndex]?.emotion?.neutral || 0))}%`}
                color="#2dd4bf"
              />
              <StatCard
                icon={<Zap size={20} />}
                title="Stress Level"
                value={`${Math.round((results[selectedFaceIndex]?.emotion?.angry || 0) + (results[selectedFaceIndex]?.emotion?.fear || 0) + (results[selectedFaceIndex]?.emotion?.sad || 0))}%`}
                color="#fb7185"
              />
              <div className="stat-card wellness-advice">
                <h3>Insights</h3>
                <p>
                  {((results[selectedFaceIndex]?.emotion?.happy || 0) + (results[selectedFaceIndex]?.emotion?.neutral || 0)) > 70 
                    ? "You're in a highly productive 'Flow' state. Keep going!" 
                    : "Slight tension detected. Consider a 2-minute breathing exercise."}
                </p>
              </div>
            </div>
          ) : (
            <>
              {results.length > 1 && (
                <div className="face-gallery">
                  <h3>Detected Faces ({results.length})</h3>
                  <div className="gallery-grid">
                    {results.map((face, idx) => (
                      <div 
                        key={idx} 
                        className={`gallery-item ${selectedFaceIndex === idx ? 'active' : ''}`}
                        onClick={() => setSelectedFaceIndex(idx)}
                      >
                        <div className="face-avatar">
                          {face.dominant_emotion.charAt(0).toUpperCase()}
                        </div>
                        <span>Face {idx + 1}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <StatCard
                icon={<Smile size={20} />}
                title="Dominant Emotion"
                value={results[selectedFaceIndex]?.dominant_emotion || "Detecting..."}
                color="#818cf8"
              />
              <StatCard
                icon={<Users size={20} />}
                title="Gender"
                value={results[selectedFaceIndex]?.dominant_gender || "Detecting..."}
                color="#c084fc"
              />
              <StatCard
                icon={<Calendar size={20} />}
                title="Estimated Age"
                value={results[selectedFaceIndex]?.age ? `${Math.round(results[selectedFaceIndex].age)} years` : "Detecting..."}
                color="#fb7185"
              />

              <EmotionBreakdown emotions={results[selectedFaceIndex]?.emotion} />
            </>
          )}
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
