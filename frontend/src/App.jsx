import React, { useRef, useEffect, useState, useCallback } from "react";
import axios from "axios";
import {
  Camera, Smile, ShieldCheck, Download, EyeOff, Eye, Volume2, VolumeX,
  Brain, Zap, Upload, FileText, Loader2, Calendar, LineChart as ChartIcon,
  MessageSquare, Send, Sparkles, AlertTriangle, X, Activity,
  PhoneCall, LayoutDashboard, Clock, Mic, MicOff, BookOpen, PenTool,
  Wand2, Lightbulb, Heart, MapPin, Search
} from "lucide-react";
import { motion, AnimatePresence } from "framer-motion";
import {
  AreaChart, Area, XAxis, YAxis, Tooltip, ResponsiveContainer,
  BarChart, Bar, Cell,
} from "recharts";
import { FaceLandmarker, FilesetResolver } from "@mediapipe/tasks-vision";
import "./App.css";

const BASE_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";
const API_URL = `${BASE_URL}/analyze`;
const HEALTH_URL = `${BASE_URL}/`;

const MOOD_COLORS = {
  happy:   { primary: "#fbbf24", glow: "rgba(251,191,36,0.4)",  bg: "rgba(251,191,36,0.05)" },
  sad:     { primary: "#60a5fa", glow: "rgba(96,165,250,0.4)",  bg: "rgba(96,165,250,0.05)" },
  angry:   { primary: "#ef4444", glow: "rgba(239,68,68,0.4)",   bg: "rgba(239,68,68,0.05)"  },
  neutral: { primary: "#94a3b8", glow: "rgba(148,163,184,0.4)", bg: "rgba(15,23,42,0.9)"    },
  surprise:{ primary: "#f472b6", glow: "rgba(244,114,182,0.4)", bg: "rgba(244,114,182,0.05)"},
  fear:    { primary: "#a855f7", glow: "rgba(168,85,247,0.4)",  bg: "rgba(168,85,247,0.05)" },
  disgust: { primary: "#84cc16", glow: "rgba(132,204,22,0.4)",  bg: "rgba(132,204,22,0.05)" },
};

const EMOTION_BAR_COLORS = ["#6366f1","#f472b6","#fbbf24","#60a5fa","#ef4444","#a855f7","#84cc16"];

const CRISIS_RESOURCES = [
  { name: "National Suicide & Crisis Lifeline", contact: "988  (Call or Text)", icon: "📞" },
  { name: "Crisis Text Line", contact: "Text HOME to 741741", icon: "💬" },
  { name: "NIMH Help Line", contact: "1-866-615-6464", icon: "🏥" },
  { name: "International SOS Directory", contact: "iasp.info/resources/Crisis_Centres/", icon: "🌍" },
];

// ─────────────────────────────────────────────────────────────────────────────
export default function App() {
  // Core refs
  const videoRef      = useRef(null);
  const canvasRef     = useRef(null);
  const meshCanvasRef = useRef(null);
  const analysisRef   = useRef(null);
  const lastSpokenRef = useRef({ emotion: "", time: 0 });
  const attentionRef  = useRef({ score: 0, eyeContact: false, yawning: false });
  const scrollRef     = useRef(null);

  // Detection state
  const [results, setResults]               = useState([]);
  const [isAnalyzing, setIsAnalyzing]       = useState(false);
  const [selectedFaceIndex, setSelectedFaceIndex] = useState(0);
  const [status, setStatus]                 = useState("Initializing...");
  const [error, setError]                   = useState(null);
  const [history, setHistory]               = useState([]);
  const [fullHistory, setFullHistory]       = useState([]);
  const [faceDetector, setFaceDetector]     = useState(null);
  const [faceLandmarks, setFaceLandmarks]   = useState(null);
  const [isModelLoading, setIsModelLoading] = useState(false);

  // UI modes
  const [privacyMode, setPrivacyMode]       = useState(false);
  const [voiceEnabled, setVoiceEnabled]     = useState(false);
  const [wellnessMode, setWellnessMode]     = useState(false);
  const [isMediaLab, setIsMediaLab]         = useState(false);
  const [mediaResults, setMediaResults]     = useState(null);
  const [isUploading, setIsUploading]       = useState(false);
  const [cyborgMode]                        = useState(true);

  // Attention metrics
  const [attentionScore, setAttentionScore] = useState(0);
  const [isEyeContact, setIsEyeContact]     = useState(false);
  const [isYawning, setIsYawning]           = useState(false);
  const [attentionHistory, setAttentionHistory] = useState([]);

  // **NEW: Advanced Eye/Pose Tracking**
  const blinkCountRef = useRef(0);
  const eyeShutFramesRef = useRef(0);
  const awayStartRef = useRef(null);

  const [blinkCount, setBlinkCount] = useState(0);
  const [isSleepy, setIsSleepy] = useState(false);
  const [lookDirection, setLookDirection] = useState("Forward");
  const [awayTimeStr, setAwayTimeStr] = useState("0s");

  // SOS
  const [showSOSModal, setShowSOSModal] = useState(false);
  const [sosEvents, setSosEvents]       = useState([]);

  // Counselor Dashboard
  const [showDashboard, setShowDashboard] = useState(false);
  const [sessionNotes, setSessionNotes]   = useState("");
  const [sessionStart]                    = useState(new Date());
  const [dashboardData, setDashboardData] = useState(null);

  // Chat
  const [chatHistory, setChatHistory] = useState([
    { role: "Buddy", text: "Hello! I'm your DeepMood Buddy. I'm here to support you today! 💙" },
  ]);
  const [chatMessage, setChatMessage]   = useState("");
  const [isChatLoading, setIsChatLoading] = useState(false);
  const [showChat, setShowChat]           = useState(false);

  // ─── NEW SYSTEMS ──────────────────────────────────
  // Voice Analytics
  const [voiceMetrics, setVoiceMetrics] = useState({ 
    pitch: 0, intensity: 0, wpm: 0, stress: 0, jitter: 0, shimmer: 0, pauses: 0,
    isRecording: false 
  });
  const voiceBaselinesRef = useRef({ pitch: 120, energy: 20, wpm: 120 });
  const voiceMetricsRef = useRef(voiceMetrics);
  const resultsRef = useRef([]);
  const audioContextRef = useRef(null);
  const analyserRef = useRef(null);
  const speechRecogRef = useRef(null);
  const wordCountRef = useRef(0);
  const wordTimeRef = useRef(Date.now());

  useEffect(() => { voiceMetricsRef.current = voiceMetrics; }, [voiceMetrics]);
  useEffect(() => { resultsRef.current = results; }, [results]);

  // Burnout Tracking
  const [showBurnoutWarning, setShowBurnoutWarning] = useState(false);

  // Dashboard AI Insights
  const [aiInsights, setAiInsights] = useState(null);
  const [isGeneratingInsights, setIsGeneratingInsights] = useState(false);

  // Journal
  const [journalNote, setJournalNote] = useState("");
  const [journalEntries, setJournalEntries] = useState([]);
  const [showJournal, setShowJournal] = useState(false);
  const [isJournalAssisting, setIsJournalAssisting] = useState(false);
  const [journalSuggestion, setJournalSuggestion] = useState(null);

  // Support Finder
  const [showSupport, setShowSupport] = useState(false);
  const [supportQuery, setSupportQuery] = useState("");
  const [supportResults, setSupportResults] = useState(null);
  const [isSupportSearching, setIsSupportSearching] = useState(false);
  const [userLocation, setUserLocation] = useState({ lat: 0, lon: 0, active: false });
  const [selectedSupport, setSelectedSupport] = useState(null);

  // Wellness Analytics
  const [fatigueScore, setFatigueScore] = useState(0);
  const [burnoutScore, setBurnoutScore] = useState(0);

  // ─── Helpers ────────────────────────────────────────────────────────────────
  const exportToCSV = () => {
    if (fullHistory.length === 0) return;
    const headers = ["Timestamp","Dominant Emotion","Age","Attention","Eye Contact","Yawning",
      "Angry","Disgust","Fear","Happy","Sad","Surprise","Neutral"];
    const rows = fullHistory.map(r => [
      r.timestamp, r.dominant_emotion, r.age, r.attention, r.eyeContact, r.yawning,
      r.emotions?.angry?.toFixed(1)||0, r.emotions?.disgust?.toFixed(1)||0,
      r.emotions?.fear?.toFixed(1)||0,  r.emotions?.happy?.toFixed(1)||0,
      r.emotions?.sad?.toFixed(1)||0,   r.emotions?.surprise?.toFixed(1)||0,
      r.emotions?.neutral?.toFixed(1)||0,
    ].join(","));
    const blob = new Blob([[headers.join(","), ...rows].join("\n")], { type: "text/csv" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `deepmood_${new Date().toISOString()}.csv`;
    document.body.appendChild(link); link.click(); document.body.removeChild(link);
  };

  // ─── NEW SYSTEM LOGIC ──────────────────────────────────────
  const toggleVoiceAnalytics = async () => {
    console.log("Toggling Voice Analytics...", voiceMetrics.isRecording);
    if (voiceMetrics.isRecording) {
      if (audioContextRef.current) { audioContextRef.current.close(); audioContextRef.current = null; }
      if (speechRecogRef.current) { speechRecogRef.current.stop(); }
      setVoiceMetrics(prev => ({ ...prev, isRecording: false }));
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const audioCtx = new (window.AudioContext || window.webkitAudioContext)();
      audioContextRef.current = audioCtx;
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 2048;
      analyserRef.current = analyser;
      const source = audioCtx.createMediaStreamSource(stream);
      source.connect(analyser);
      const dataArray = new Float32Array(analyser.fftSize);
      
      const pitchHistory = [];
      const energyHistory = [];
      const ampPeaks = [];
      let lastSilenceStart = 0;
      let hasStartedSpeaking = false;
      
      const updateAudio = () => {
        if (!analyserRef.current) return;
        analyser.getFloatTimeDomainData(dataArray);
        
        // 1. Energy / RMS Loudness
        let sum = 0;
        let peak = 0;
        for(let i=0; i<dataArray.length; i++) {
          const val = dataArray[i];
          sum += val*val;
          if (Math.abs(val) > peak) peak = Math.abs(val);
        }
        const energyPct = Math.min(100, Math.round(Math.sqrt(sum/dataArray.length) * 1000));
        
        // 2. Pitch (F0) via Zero Crossings
        let crossings = 0;
        let lastCrossing = 0;
        const periods = [];
        for(let i=1; i<dataArray.length; i++) {
          if(dataArray[i-1]>0 && dataArray[i]<=0) {
            crossings++;
            if (lastCrossing > 0) periods.push(i - lastCrossing);
            lastCrossing = i;
          }
        }
        const pitchScore = Math.min(100, Math.max(0, Math.round((((audioCtx.sampleRate/dataArray.length)*crossings) - 85)/1.7)));
        
        // 3. Jitter (Pitch Variation) & Shimmer (Amplitude Variation)
        let jitterVal = 0;
        if (periods.length > 2) {
          let diffSum = 0;
          let avgPeriod = periods.reduce((a,b)=>a+b,0)/periods.length;
          for(let i=1; i<periods.length; i++) diffSum += Math.abs(periods[i] - periods[i-1]);
          jitterVal = Math.min(100, (diffSum / (periods.length - 1)) / (avgPeriod || 1) * 200);
        }

        ampPeaks.push(peak);
        if (ampPeaks.length > 50) ampPeaks.shift();
        let shimmerVal = 0;
        if (ampPeaks.length > 2) {
          let diffSum = 0;
          let avgPeak = ampPeaks.reduce((a,b)=>a+b,0)/ampPeaks.length;
          for(let i=1; i<ampPeaks.length; i++) diffSum += Math.abs(ampPeaks[i] - ampPeaks[i-1]);
          shimmerVal = Math.min(100, (diffSum / (ampPeaks.length - 1)) / (avgPeak || 0.001) * 100);
        }

        // 4. Baseline & Stress Formula
        if (pitchScore > 30) {
          pitchHistory.push(pitchScore);
          if (pitchHistory.length > 100) pitchHistory.shift();
          const runningAvg = pitchHistory.reduce((a,b)=>a+b,0)/pitchHistory.length;
          voiceBaselinesRef.current.pitch = (voiceBaselinesRef.current.pitch * 0.95) + (runningAvg * 0.05);
        }
        
        // Stress Components (0.25 Pitch + 0.20 Rate + 0.20 Jitter + 0.15 Shimmer + 0.20 Emotion)
        const pitchNorm = Math.max(0, (pitchScore - voiceBaselinesRef.current.pitch) / 40);
        const rateNorm  = Math.max(0, (voiceMetricsRef.current.wpm - voiceBaselinesRef.current.wpm) / 100);
        const jitterNorm = jitterVal / 100;
        const shimmerNorm = shimmerVal / 100;
        
        const curE = resultsRef.current[selectedFaceIndex]?.emotion || {};
        const emotionNorm = ((curE.sad||0) + (curE.fear||0) + (curE.angry||0)) / 100;

        const stressScore = (0.25 * pitchNorm) + (0.20 * rateNorm) + (0.20 * jitterNorm) + (0.15 * shimmerNorm) + (0.20 * emotionNorm);
        const finalStress = Math.min(100, Math.round(stressScore * 100));

        // 5. Interruption Detection (Pauses > 1.5s after speech detection)
        if (energyPct > 15) hasStartedSpeaking = true;
        
        if (hasStartedSpeaking && energyPct < 5) {
          if (lastSilenceStart === 0) lastSilenceStart = Date.now();
          else if (Date.now() - lastSilenceStart > 1500) {
            setVoiceMetrics(p => ({ ...p, pauses: p.pauses + 1 }));
            lastSilenceStart = Date.now();
          }
        } else {
          lastSilenceStart = 0;
        }

        setVoiceMetrics(prev => ({ 
          ...prev, 
          pitch: pitchScore||0, 
          intensity: energyPct||0, 
          stress: finalStress,
          jitter: Math.round(jitterVal),
          shimmer: Math.round(shimmerVal)
        }));
        
        if (audioContextRef.current) requestAnimationFrame(updateAudio);
      };
      updateAudio();

      const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
      if (SpeechRecognition) {
        const recog = new SpeechRecognition();
        recog.continuous = true;
        recog.interimResults = true;
        recog.onresult = (e) => {
          for (let i = e.resultIndex; i < e.results.length; ++i) {
            if (e.results[i].isFinal) wordCountRef.current += e.results[i][0].transcript.trim().split(" ").length;
          }
          const wpm = Math.round(wordCountRef.current / Math.max(0.1, (Date.now() - wordTimeRef.current)/60000));
          setVoiceMetrics(prev => ({ ...prev, wpm }));
        };
        recog.start();
        speechRecogRef.current = recog;
      }
      wordCountRef.current = 0; wordTimeRef.current = Date.now();
      setVoiceMetrics(prev => ({ ...prev, isRecording: true }));
    } catch (err) { console.error("Audio denied", err); }
  };

  const generateInsights = async () => {
    if (!dashboardData) return;
    setIsGeneratingInsights(true);
    try {
      const resp = await axios.post(`${BASE_URL}/generate-insights`, {
        session_count: dashboardData.session_count, emotion_distribution: dashboardData.emotion_distribution,
        avg_attention: dashboardData.avg_attention, yawn_rate: dashboardData.yawn_rate,
        eye_contact_rate: dashboardData.eye_contact_rate, sos_events_count: dashboardData.sos_events.length
      });
      setAiInsights(resp.data.insights);
    } catch { setAiInsights("Failed to fetch insights."); } finally { setIsGeneratingInsights(false); }
  };

  const fetchJournals = async () => { try { const r = await axios.get(`${BASE_URL}/journal`); setJournalEntries(r.data.entries); } catch{} };
  const saveJournal = async (e) => {
    e.preventDefault(); if(!journalNote.trim()) return;
    try { await axios.post(`${BASE_URL}/journal`,{timestamp:new Date().toLocaleTimeString(),emotion:results[selectedFaceIndex]?.dominant_emotion||"neutral",note:journalNote}); setJournalNote(""); fetchJournals(); setShowJournal(false); } catch(err){ alert("Failed to save. Did you restart the python backend?"); }
  };

  const exportJournalToCSV = () => {
    if (journalEntries.length === 0) return;
    const headers = ["Timestamp", "Emotion", "Note"];
    const rows = journalEntries.map(e => `"${e.timestamp}","${e.emotion}","${e.note.replace(/"/g, '""')}"`);
    const blob = new Blob([[headers.join(","), ...rows].join("\n")], { type: "text/csv" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = `deepmood_journal_${new Date().toISOString()}.csv`;
    document.body.appendChild(link); link.click(); document.body.removeChild(link);
  };

  const handleAIAssist = async (action) => {
    setIsJournalAssisting(true); setJournalSuggestion(null);
    try {
      const resp = await axios.post(`${BASE_URL}/journal-assist`, {
        note: journalNote, emotion: results[selectedFaceIndex]?.dominant_emotion || "neutral", action
      });
      if (resp.data.result) {
        if (action === "suggest") setJournalSuggestion(resp.data.result);
        else setJournalNote(resp.data.result);
      } else if (resp.data.error) alert(resp.data.error);
    } catch { alert("AI Assist failed. Make sure backend is running and OPENAI_API_KEY is set."); } 
    finally { setIsJournalAssisting(false); }
  };

  const searchSupport = async (e) => {
    if (e) e.preventDefault();
    if (!userLocation.active) {
      alert("Please enable GPS location to find support near you.");
      return;
    }
    setIsSupportSearching(true);
    try {
      const resp = await axios.post(`${BASE_URL}/search-support`, {
        query: supportQuery || "help near me",
        lat: userLocation.lat,
        lon: userLocation.lon
      });
      setSupportResults(resp.data);
    } catch (err) {
      console.error("Support search failed", err);
    } finally {
      setIsSupportSearching(false);
    }
  };

  const handleFindSupport = () => {
    setShowSupport(true);
    if ("geolocation" in navigator) {
      navigator.geolocation.getCurrentPosition(
        (pos) => {
          setUserLocation({ lat: pos.coords.latitude, lon: pos.coords.longitude, active: true });
        },
        () => {
          console.log("Geolocation denied, using default VIT Vellore coordinates.");
          setUserLocation({ lat: 12.9692, lon: 79.1559, active: false });
        }
      );
    }
  };

  const checkHealth = async () => {
    try {
      const r = await axios.get(HEALTH_URL);
      if (r.data.status === "healthy") { setStatus("System Online"); setError(null); }
    } catch { setStatus("Backend Offline"); setError("Please ensure the Python backend is running."); }
  };

  const startWebcam = async () => {
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1280, height: 720 } });
      if (videoRef.current) videoRef.current.srcObject = stream;
    } catch { setError("Webcam access denied. Please enable camera permissions."); }
  };

  const stopWebcam = () => {
    videoRef.current?.srcObject?.getTracks().forEach(t => t.stop());
  };

  const updateHistory = useCallback((emotions) => {
    setHistory(prev => [...prev, { time: new Date().toLocaleTimeString().split(" ")[0], ...emotions }].slice(-15));
  }, []);

  // ─── Attention Metrics ──────────────────────────────────────────────────────
  const computeAttentionMetrics = useCallback((points) => {
    if (!points || points.length < 468) return null;
    try {
      // Eye Aspect Ratio (EAR)
      const leftEAR  = Math.abs(points[159].y - points[145].y) / (Math.abs(points[133].x - points[33].x)  || 0.001);
      const rightEAR = Math.abs(points[386].y - points[374].y) / (Math.abs(points[263].x - points[362].x) || 0.001);
      const avgEAR   = (leftEAR + rightEAR) / 2;

      // ─── NEW: Blink & Drowsiness Tracking ───
      // If EAR drops below threshold (~0.15) consider eye shut
      if (avgEAR < 0.15) {
        eyeShutFramesRef.current += 1;
        // Drowsy if eyes closed for ~15 frames (half a second)
        if (eyeShutFramesRef.current > 15 && !isSleepy) setIsSleepy(true);
      } else {
        // If eyes just opened after being shut for a short duration (normal blink)
        if (eyeShutFramesRef.current > 0 && eyeShutFramesRef.current <= 15) {
           blinkCountRef.current += 1;
           setBlinkCount(blinkCountRef.current);
        }
        eyeShutFramesRef.current = 0;
        if (isSleepy) setIsSleepy(false);
      }

      // Mouth Aspect Ratio (MAR) — yawn detection
      const MAR = Math.abs(points[13].y - points[14].y) / (Math.abs(points[291].x - points[61].x) || 0.001);

      // Iris-based eye contact (needs 478+ landmarks with refineLandmarks)
      let eyeContact = false;
      if (points.length >= 478) {
        const leftIris   = points[468];
        const eyeCenterX = (points[33].x + points[133].x) / 2;
        const eyeWidth   = Math.abs(points[133].x - points[33].x) || 0.001;
        const deviation  = Math.abs(leftIris.x - eyeCenterX) / eyeWidth;
        eyeContact = deviation < 0.28 && avgEAR > 0.14;
      } else {
        // Fallback: estimate from head rotation
        eyeContact = Math.abs(points[1].x - 0.5) < 0.1 && avgEAR > 0.14;
      }

      // ─── NEW: Head Pose Estimation (Yaw & Pitch) ───
      // Z-depth calculation for Yaw
      const leftTempleZ = points[234].z;
      const rightTempleZ = points[454].z;
      const yawDiff = rightTempleZ - leftTempleZ; // Positive means looking left, Negative means looking right

      // Pitch calculation: Nose relative to Chin/Forehead
      const noseY = points[1].y;
      const chinY = points[152].y;
      const foreheadY = points[10].y;
      const pitchRatio = Math.abs(noseY - chinY) / (Math.abs(noseY - foreheadY) || 0.001);

      let currentLookDir = "Forward";
      if (yawDiff > 0.04) currentLookDir = "Right";
      else if (yawDiff < -0.04) currentLookDir = "Left";
      else if (pitchRatio < 0.70) currentLookDir = "Down";
      else if (pitchRatio > 1.3) currentLookDir = "Up";
      
      setLookDirection(currentLookDir);

      // Distraction / Away Timer Tracker
      if (currentLookDir !== "Forward") {
        if (!awayStartRef.current) awayStartRef.current = Date.now();
        const awaySecs = Math.floor((Date.now() - awayStartRef.current)/1000);
        setAwayTimeStr(`${awaySecs}s`);
      } else {
        awayStartRef.current = null;
        setAwayTimeStr("0s");
      }

      // Head pose (normalized 0-1; 0 = center facing)
      const headRotation = Math.abs(points[1].x - 0.5);

      // Attention score 0-100
      const headScore    = currentLookDir === "Forward" ? 1 : 0.2; // Severely penalize score if not looking forward
      const eyeOpenScore = Math.min(1, avgEAR / 0.25);
      const contactScore = eyeContact ? 1 : 0.4;
      const yawPenalty   = MAR > 0.38 ? 0.25 : 0;
      const raw = (headScore * 0.4 + eyeOpenScore * 0.3 + contactScore * 0.3) - yawPenalty;
      const attention = Math.round(Math.min(100, Math.max(0, raw * 100)));

      return { EAR: avgEAR, MAR, eyeContact, yawning: MAR > 0.38, attention, headRotation };
    } catch { return null; }
  }, [isSleepy]);

  // ─── File Upload ────────────────────────────────────────────────────────────
  const handleFileUpload = async (event) => {
    const file = event.target.files[0];
    if (!file) return;
    setIsUploading(true); setStatus("Processing File..."); setError(null);
    const formData = new FormData();
    formData.append("file", file);
    try {
      const response = await axios.post(`${BASE_URL}/analyze-document`, formData);
      if (response.data.results) { setMediaResults(response.data); setStatus("Analysis Complete"); }
      else if (response.data.error) setError(response.data.error);
    } catch { setError("Failed to process file. Make sure backend is running."); }
    finally { setIsUploading(false); }
  };

  // ─── Capture & Analyze ──────────────────────────────────────────────────────
  const captureAndAnalyze = useCallback(async () => {
    if (!videoRef.current || !canvasRef.current || isAnalyzing || status !== "System Online") return;
    setIsAnalyzing(true);
    canvasRef.current.getContext("2d").drawImage(videoRef.current, 0, 0, 640, 360);
    canvasRef.current.toBlob(async (blob) => {
      if (!blob) { setIsAnalyzing(false); return; }
      const fd = new FormData();
      fd.append("file", blob, "frame.jpg");
      try {
        const loadTimer = setTimeout(() => { setIsModelLoading(true); setStatus("Loading Models..."); }, 2000);
        const response  = await axios.post(API_URL, fd);
        clearTimeout(loadTimer); setIsModelLoading(false); setStatus("System Online");
        if (response.data.results) {
          const res = response.data.results;
          setResults(res);
          if (selectedFaceIndex >= res.length) setSelectedFaceIndex(0);
          if (res.length > 0) {
            updateHistory(res[0].emotion);
            const attn = attentionRef.current;
            const entry = {
              timestamp: new Date().toLocaleTimeString(),
              dominant_emotion: res[0].dominant_emotion,
              age: Math.round(res[0].age),
              attention: attn.score,
              eyeContact: attn.eyeContact,
              yawning: attn.yawning,
              emotions: res[0].emotion,
            };
            setFullHistory(prev => [...prev, entry]);
            // Log to backend for counselor dashboard (fire-and-forget)
            axios.post(`${BASE_URL}/log-session`, {
              timestamp: entry.timestamp,
              dominant_emotion: entry.dominant_emotion,
              age: entry.age,
              attention: entry.attention,
              eyeContact: entry.eyeContact,
              yawning: entry.yawning,
              fatigue: Math.round(fatigueScore),
              burnout: Math.round(burnoutScore),
              vocal_stress: voiceMetricsRef.current.stress
            }).catch(() => {});
          }
        } else if (response.data.error) setError(`Model Error: ${response.data.error}`);
      } catch (err) {
        console.error("Inference failed:", err.message);
        setError("Network error: Backend might be slow or disconnected.");
      } finally { setIsAnalyzing(false); }
    }, "image/jpeg", 0.6);
  }, [isAnalyzing, status, updateHistory, selectedFaceIndex]);

  // ─── Chat ────────────────────────────────────────────────────────────────────
  const sendChatMessage = async (e) => {
    if (e) e.preventDefault();
    if (!chatMessage.trim() || isChatLoading) return;
    const userText = chatMessage;
    setChatMessage("");
    setChatHistory(prev => [...prev, { role: "User", text: userText }]);
    setIsChatLoading(true);
    try {
      const emotion = results[selectedFaceIndex]?.dominant_emotion || "Neutral";
      const resp = await axios.post(`${BASE_URL}/chat`, {
        message: userText,
        emotion,
        attention: attentionRef.current.score,
        yawning: attentionRef.current.yawning,
      });
      setChatHistory(prev => [...prev, { role: "Buddy", text: resp.data.response || resp.data.error }]);
    } catch {
      setChatHistory(prev => [...prev, { role: "Buddy", text: "Sorry, I'm having trouble connecting right now." }]);
    } finally { setIsChatLoading(false); }
  };

  // ─── SOS ─────────────────────────────────────────────────────────────────────
  const triggerSOS = async () => {
    setShowSOSModal(true);
    const event = {
      timestamp: new Date().toLocaleTimeString(),
      emotion: results[0]?.dominant_emotion || "unknown",
      attention: attentionRef.current.score,
      id: Date.now(),
    };
    setSosEvents(prev => [event, ...prev]);
    axios.post(`${BASE_URL}/sos`, event).catch(() => {});
  };

  // ─── Dashboard ───────────────────────────────────────────────────────────────
  const fetchDashboard = async () => {
    try {
      const resp = await axios.get(`${BASE_URL}/dashboard-data`);
      setDashboardData(resp.data);
    } catch { setDashboardData(null); }
  };

  // ─── useEffects ──────────────────────────────────────────────────────────────
  useEffect(() => { analysisRef.current = captureAndAnalyze; }, [captureAndAnalyze]);
  
  useEffect(() => { fetchJournals(); }, []);

  // Burnout Evaluation
  useEffect(() => {
    if (fullHistory.length < 15) return;
    const recent = fullHistory.slice(-15);
    const avgAttn = recent.reduce((s,r)=>s+r.attention,0) / recent.length;
    let negCount = 0, yawnCount = 0;
    recent.forEach(r => {
      if (["sad","fear","angry"].includes(r.dominant_emotion)) negCount++;
      if (r.yawning) yawnCount++;
    });
    if (avgAttn < 45 && negCount > 7 && yawnCount >= 2) setShowBurnoutWarning(true);
    else setShowBurnoutWarning(false);
  }, [fullHistory]);

  // Init MediaPipe with iris refinement (478 landmarks)
  useEffect(() => {
    (async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks(
          "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@latest/wasm"
        );
        const lm = await FaceLandmarker.createFromOptions(vision, {
          baseOptions: {
            modelAssetPath: "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
            delegate: "GPU",
          },
          runningMode: "VIDEO",
          numFaces: 1,
          refineLandmarks: true,
        });
        setFaceDetector(lm);
      } catch (e) { console.error("MediaPipe init error:", e); }
    })();
  }, []);

  // Detection + attention computation loop
  useEffect(() => {
    let af;
    const run = async () => {
      if (faceDetector && videoRef.current && videoRef.current.readyState >= 2) {
        const result = faceDetector.detectForVideo(videoRef.current, performance.now());
        if (result.faceLandmarks?.[0]) {
          const pts = result.faceLandmarks[0];
          setFaceLandmarks(pts);
          const m = computeAttentionMetrics(pts);
          if (m) {
            setAttentionScore(m.attention);
            setIsEyeContact(m.eyeContact);
            setIsYawning(m.yawning);
            attentionRef.current = { score: m.attention, eyeContact: m.eyeContact, yawning: m.yawning };
            
            // **NEW: Fatigue & Burnout Calculation (Enhanced Accuracy)**
            const sleepP = isSleepy ? 50 : 0;
            const yawnP  = m.yawning ? 40 : 0;
            const slowSpeechP = (voiceMetricsRef.current.isRecording && voiceMetricsRef.current.wpm > 0 && voiceMetricsRef.current.wpm < 85) ? 25 : 0;
            
            // Add Stress linkage: sustained stress causes fatigue
            const stressImpact = voiceMetricsRef.current.stress * 0.4;
            // Baseline Fatigue Floor (representing general daily tiredness)
            const fatigueFloor = 35; 

            const curFatigue = Math.min(100, fatigueFloor + sleepP + yawnP + slowSpeechP + stressImpact);
            setFatigueScore(prev => (prev * 0.95) + (curFatigue * 0.05)); // Faster smoothing for responsiveness

            const curBurnout = Math.min(100, (voiceMetricsRef.current.stress * 0.5) + ((100 - m.attention) * 0.2) + (fatigueScore * 0.3));
            setBurnoutScore(prev => (prev * 0.99) + (curBurnout * 0.01));

            setAttentionHistory(prev =>
              [...prev, { time: new Date().toLocaleTimeString().split(" ")[0], attention: m.attention, eyeContact: m.eyeContact ? 100 : 0 }].slice(-30)
            );
          }
        } else {
          setFaceLandmarks(null);
        }
      }
      af = requestAnimationFrame(run);
    };
    run();
    return () => cancelAnimationFrame(af);
  }, [faceDetector, computeAttentionMetrics]);

  // Sci-fi HUD overlay
  useEffect(() => {
    if (!cyborgMode || !faceLandmarks || !meshCanvasRef.current || !videoRef.current) return;
    const canvas = meshCanvasRef.current;
    const ctx    = canvas.getContext("2d");
    const video  = videoRef.current;
    const dominant    = results[0]?.dominant_emotion || "neutral";
    const emotionColor = MOOD_COLORS[dominant]?.primary || "#00f2ff";
    canvas.width  = video.clientWidth;
    canvas.height = video.clientHeight;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const pts = faceLandmarks;
    const xs  = pts.map(p => p.x * canvas.width);
    const ys  = pts.map(p => p.y * canvas.height);
    const [minX, maxX, minY, maxY] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
    const pad = 20, cs = 15;
    // Bounding box
    ctx.strokeStyle = emotionColor; ctx.lineWidth = 2;
    ctx.shadowBlur = 15; ctx.shadowColor = emotionColor;
    ctx.beginPath();
    ctx.moveTo(minX-pad+cs,minY-pad); ctx.lineTo(minX-pad,minY-pad); ctx.lineTo(minX-pad,minY-pad+cs);
    ctx.moveTo(maxX+pad-cs,minY-pad); ctx.lineTo(maxX+pad,minY-pad); ctx.lineTo(maxX+pad,minY-pad+cs);
    ctx.moveTo(minX-pad+cs,maxY+pad); ctx.lineTo(minX-pad,maxY+pad); ctx.lineTo(minX-pad,maxY+pad-cs);
    ctx.moveTo(maxX+pad-cs,maxY+pad); ctx.lineTo(maxX+pad,maxY+pad); ctx.lineTo(maxX+pad,maxY+pad-cs);
    ctx.stroke();
    // Biometric tags
    const features = [
      { name:"EYE_L",idx:159,side:-1 },{ name:"EYE_R",idx:386,side:1 },
      { name:"LIP_U",idx:13, side:-1 },{ name:"CHEEK_L",idx:205,side:-1 },{ name:"CHEEK_R",idx:425,side:1 }
    ];
    ctx.setLineDash([]);
    features.forEach(f => {
      const p=pts[f.idx], x=p.x*canvas.width, y=p.y*canvas.height;
      const lx=f.side===-1?minX-pad-40:maxX+pad+40;
      ctx.strokeStyle="rgba(255,255,255,0.4)"; ctx.beginPath(); ctx.moveTo(x,y); ctx.lineTo(lx,y); ctx.stroke();
      ctx.fillStyle=emotionColor; ctx.font="8px monospace";
      ctx.fillText(f.name, lx+(f.side===-1?-30:5), y+3);
      ctx.fillRect(lx-2,y-2,4,4);
    });
    // Iris rings
    const eyeColor = isEyeContact ? "rgba(0,255,128,0.7)" : "rgba(0,242,255,0.5)";
    ctx.setLineDash([2,2]);
    [pts[159], pts[386]].forEach(e => {
      ctx.strokeStyle = eyeColor;
      ctx.beginPath(); ctx.ellipse(e.x*canvas.width, e.y*canvas.height, 16, 10, 0, 0, Math.PI*2); ctx.stroke();
    });
    ctx.setLineDash([]);
    // Face mesh
    ctx.strokeStyle="rgba(255,255,255,0.4)"; ctx.fillStyle="rgba(255,255,255,0.05)"; ctx.lineWidth=0.5;
    const dm=(idx,close=false,fill=false)=>{
      ctx.beginPath();
      idx.forEach((i,n)=>{ const p=pts[i]; n===0?ctx.moveTo(p.x*canvas.width,p.y*canvas.height):ctx.lineTo(p.x*canvas.width,p.y*canvas.height); });
      if(close)ctx.closePath(); if(fill)ctx.fill(); ctx.stroke();
    };
    dm([10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109,10],true,true);
    dm([33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246,33],true);
    dm([263,249,390,373,374,380,381,382,362,398,384,385,386,387,388,466,263],true);
    dm([61,146,91,181,84,17,314,405,321,375,291,308,324,318,402,317,14,87,178,88,95,61],true);
    dm([168,6,197,195,5,4,1,19,94,2,98]);
    // Status labels
    ctx.fillStyle=emotionColor; ctx.font="bold 12px monospace";
    ctx.fillText(dominant.toUpperCase(), minX-pad, minY-pad-10);
    ctx.fillStyle="#ffffff"; ctx.font="9px monospace";
    const tick=new Date().getTime().toString().slice(-6);
    ctx.fillText(`ID: DEEP-MOOD-${Math.floor(results[0]?.age||0)}`, minX-pad, maxY+pad+20);
    ctx.fillText(`ATTN: ${attentionScore}%`, minX-pad, maxY+pad+32);
    ctx.fillText(isEyeContact?"👁 CONTACT":"⚠ NO_CONTACT", maxX+pad-80, minY-pad-10);
    ctx.fillText(`SCAN_TICK: ${tick}`, maxX+pad-70, maxY+pad+20);
    if(isYawning){ ctx.fillStyle="#fbbf24"; ctx.font="bold 10px monospace"; ctx.fillText("⚡ YAWN DETECTED", minX-pad, maxY+pad+44); }
  }, [faceLandmarks, cyborgMode, results, isEyeContact, isYawning, attentionScore]);

  // Theme + voice
  useEffect(() => {
    const dominant = results[0]?.dominant_emotion || "neutral";
    const colors   = MOOD_COLORS[dominant] || MOOD_COLORS.neutral;
    document.documentElement.style.setProperty("--primary", colors.primary);
    document.documentElement.style.setProperty("--primary-glow", colors.glow);
    document.documentElement.style.setProperty("--bg-glow", colors.bg);
    if (voiceEnabled && results[0]) {
      const now = Date.now(), conf = results[0].emotion[dominant];
      if (dominant !== lastSpokenRef.current.emotion || now - lastSpokenRef.current.time > 8000) {
        if (conf > 50) {
          const u = new SpeechSynthesisUtterance(`You seem ${Math.round(conf)}% ${dominant}.`);
          u.rate = 0.9; window.speechSynthesis.cancel(); window.speechSynthesis.speak(u);
          lastSpokenRef.current = { emotion: dominant, time: now };
        }
      }
    }
  }, [results, voiceEnabled]);

  // Startup
  useEffect(() => {
    checkHealth(); startWebcam();
    // Optimized interval to 500ms to balance accuracy and CPU load
    const iv = setInterval(() => { if (analysisRef.current) analysisRef.current(); }, 500);
    return () => { clearInterval(iv); stopWebcam(); };
  }, []);

  // Chat scroll
  useEffect(() => { if (scrollRef.current) scrollRef.current.scrollTop = scrollRef.current.scrollHeight; }, [chatHistory]);

  // Emotion-based auto-chat
  useEffect(() => {
    const dominant = results[0]?.dominant_emotion;
    const msgs = {
      sad:   "I noticed you might be feeling down. I'm here for you 💙",
      fear:  "You look a little anxious. Take a deep breath — I'm right here 🌿",
      angry: "Something seems to be bothering you. Want to talk about it? 🤝",
    };
    if (msgs[dominant] && chatHistory.length === 1 && !showChat) {
      setShowChat(true);
      setChatHistory(prev => [...prev, { role: "Buddy", text: msgs[dominant] }]);
    }
  }, [results]); // eslint-disable-line

  const currentEmotion = results[selectedFaceIndex]?.dominant_emotion || "neutral";

  // ─── Render ─────────────────────────────────────────────────────────────────
  return (
    <div className="app-container">
      {/* Header */}
      <header className="header">
        <motion.div initial={{ opacity:0,y:-20 }} animate={{ opacity:1,y:0 }} transition={{ duration:0.6 }} className="header-centered">
          <h1>DeepMood</h1>
          <div className="header-controls">
            <button className={`nav-btn ${isMediaLab?"active":""}`} onClick={() => { if(!isMediaLab)stopWebcam();else startWebcam(); setIsMediaLab(!isMediaLab); }}>
              {isMediaLab ? <Camera size={18}/> : <Upload size={18}/>}
              {isMediaLab ? "Live Mode" : "Media Lab"}
            </button>
            <button className="nav-btn dashboard-btn" onClick={() => { setShowDashboard(true); fetchDashboard(); }}>
              <LayoutDashboard size={18}/> Dashboard
            </button>
            <button className="nav-btn" style={{ color: "#34d399", borderColor: "rgba(52,211,153,0.3)" }} onClick={() => setShowJournal(true)}>
              <BookOpen size={18}/> Journal
            </button>
            <button className="nav-btn" style={{ color: "#60a5fa", borderColor: "rgba(96,165,250,0.3)" }} onClick={handleFindSupport}>
              <Heart size={18}/> Find Support
            </button>
            <button className="sos-btn" onClick={triggerSOS} title="Emergency SOS">
              <AlertTriangle size={18}/> SOS
            </button>
            <div className={`status-badge ${status?status.toLowerCase().replace(/[^a-z]/g,"-"):"initializing"}`}>
              {isModelLoading ? "📡 Loading Models..." : (status||"Initializing...")}
            </div>
          </div>
        </motion.div>
      </header>

      {/* Main */}
      <main className="main-content">
        {/* Left panel */}
        <div className="left-panel">
          {isMediaLab ? (
            <div className="media-lab-container">
              <div className="upload-zone">
                <Upload size={48} className="upload-icon"/>
                <h2>Media Intelligence Lab</h2>
                <p>Upload Images, PDFs or CSVs for deep emotional scanning</p>
                <input type="file" id="file-upload" onChange={handleFileUpload} accept=".jpg,.jpeg,.png,.pdf,.csv" hidden/>
                <label htmlFor="file-upload" className="upload-button">
                  {isUploading ? <Loader2 className="animate-spin"/> : "Select Document"}
                </label>
              </div>
              {mediaResults && (
                <motion.div initial={{ opacity:0,y:20 }} animate={{ opacity:1,y:0 }} className="media-report-card">
                  <div className="report-header"><FileText size={20}/><h3>Document Analysis Report</h3></div>
                  <div className="report-stats">
                    <div className="report-stat-item"><span className="label">File Name</span><span className="value">{mediaResults.filename}</span></div>
                    <div className="report-stat-item"><span className="label">Faces Detected</span><span className="value">{mediaResults.count}</span></div>
                  </div>
                  <div className="results-scroll-area">
                    {mediaResults.results.map((res,i) => (
                      <div key={i} className="media-result-row">
                        <span>Page {res.page}</span>
                        <span className="emotion-pill" style={{ background: MOOD_COLORS[res.dominant_emotion]?.bg }}>{res.dominant_emotion}</span>
                        <span>{Math.round(res.age)}y</span>
                      </div>
                    ))}
                  </div>
                </motion.div>
              )}
            </div>
          ) : (
            <>
              <div className="webcam-container">
                <video ref={videoRef} autoPlay muted playsInline className={`webcam-feed ${privacyMode?"privacy-blur":""}`}/>
                <canvas ref={canvasRef} width="640" height="360" style={{ display:"none" }}/>
                <canvas ref={meshCanvasRef} className="cyborg-overlay"/>
                <div className="webcam-controls">
                  <button className={`control-btn ${wellnessMode?"active":""}`} onClick={() => setWellnessMode(!wellnessMode)}>
                    {wellnessMode ? <Brain size={18}/> : <Zap size={18}/>}
                    {wellnessMode ? "Wellness" : "Analytics"}
                  </button>
                  <button className={`control-btn ${voiceMetrics.isRecording?"active":""}`} onClick={toggleVoiceAnalytics} style={voiceMetrics.isRecording?{background:"#ef4444",borderColor:"#ef4444"}:{}}>
                    {voiceMetrics.isRecording ? <Mic size={18}/> : <MicOff size={18}/>} Speech Telemetry
                  </button>
                  <button className={`control-btn ${voiceEnabled?"active":""}`} onClick={() => setVoiceEnabled(!voiceEnabled)}>
                    {voiceEnabled ? <Volume2 size={18}/> : <VolumeX size={18}/>} Automated Narration
                  </button>
                  <button className={`control-btn ${privacyMode?"active":""}`} onClick={() => setPrivacyMode(!privacyMode)}>
                    {privacyMode ? <Eye size={18}/> : <EyeOff size={18}/>}
                    {privacyMode ? "Show" : "Privacy"}
                  </button>
                </div>
                
                {/* Burnout Alert */}
                <AnimatePresence>
                  {showBurnoutWarning && (
                    <motion.div initial={{ opacity:0, scale:0.9 }} animate={{ opacity:1, scale:1 }} exit={{ opacity:0 }} className="burnout-alert-overlay">
                      <AlertTriangle size={48} color="#ef4444" style={{ margin:"0 auto" }}/>
                      <h2>Critical Alert</h2>
                      <p>Possible burnout risk detected based on prolonged low attention, stress, and fatigue indicators. Please consider taking a break.</p>
                      <button className="nav-btn" style={{ margin:"1rem auto 0", background:"#ef4444", color:"#fff" }} onClick={() => setShowBurnoutWarning(false)}>Acknowledge</button>
                    </motion.div>
                  )}
                </AnimatePresence>

                {error && <div className="error-overlay"><p>{error}</p></div>}
              </div>

              {/* Attention metrics bar */}
              <div className="attention-bar">
                <AttentionPill icon="👁" label="Eye Contact" active={isEyeContact} color="#00e5a0"/>
                <AttentionPill icon="🥱" label="Yawning"    active={isYawning}    color="#fbbf24" warn/>
                <div className="attn-score-pill">
                  <Activity size={14}/>
                  <span>Attention</span>
                  <div className="attn-score-bar">
                    <motion.div className="attn-score-fill" animate={{ width:`${attentionScore}%` }}
                      style={{ background: attentionScore>60?"#00e5a0":attentionScore>35?"#fbbf24":"#ef4444" }}/>
                  </div>
                  <span className="attn-pct">{attentionScore}%</span>
                </div>
              </div>

              {/* Emotion trend chart */}
              <div className="analytics-card">
                <div className="card-header" style={{ justifyContent:"space-between",width:"100%" }}>
                  <div style={{ display:"flex",alignItems:"center",gap:"12px" }}>
                    <ChartIcon size={20}/><h3>Emotion Trends</h3>
                  </div>
                  <button onClick={exportToCSV} className="export-button" disabled={fullHistory.length===0}>
                    <Download size={16}/> Export Session
                  </button>
                </div>
                <div className="chart-container">
                  <ResponsiveContainer width="100%" height={200}>
                    <AreaChart data={history}>
                      <defs>
                        <linearGradient id="cH" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%" stopColor="#fbbf24" stopOpacity={0.3}/>
                          <stop offset="95%" stopColor="#fbbf24" stopOpacity={0}/>
                        </linearGradient>
                      </defs>
                      <XAxis dataKey="time" hide/>
                      <YAxis hide domain={[0,100]}/>
                      <Tooltip contentStyle={{ backgroundColor:"#1e293b",border:"none",borderRadius:"12px",fontSize:"12px" }}/>
                      <Area type="monotone" dataKey="happy"   stroke="#fbbf24" fill="url(#cH)" strokeWidth={2} isAnimationActive={false}/>
                      <Area type="monotone" dataKey="neutral" stroke="#94a3b8" fill="transparent" strokeWidth={1} isAnimationActive={false}/>
                      <Area type="monotone" dataKey="sad"     stroke="#60a5fa" fill="transparent" strokeWidth={1} isAnimationActive={false}/>
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>
            </>
          )}
        </div>

        {/* Right stats panel */}
        <div className="stats-panel">
          {wellnessMode ? (
            <div className="wellness-stats">
              {(() => {
                const emotionalZen = (results[selectedFaceIndex]?.emotion?.happy || 0) + (results[selectedFaceIndex]?.emotion?.neutral || 0) * 0.7; // Neutral is less 'Zen' than Happy
                const focusBonus = (attentionScore * 0.2); // Reduced weight of focus in Zen
                const rawZen = (emotionalZen * 0.4) + focusBonus;
                
                const emotionalStress = (results[selectedFaceIndex]?.emotion?.angry || 0) + (results[selectedFaceIndex]?.emotion?.fear || 0) + (results[selectedFaceIndex]?.emotion?.sad || 0) + (results[selectedFaceIndex]?.emotion?.disgust || 0);
                const vocalStress = voiceMetrics.stress;
                // High sensitivity: vocal stress and negative emotions amplified
                const rawStress = ((emotionalStress * 0.6) + (vocalStress * 0.5) + (voiceMetrics.pauses * 1.5)) * 1.3; 

                // Add a psychological 'Stress Floor' (baseline arousal)
                const biasedStress = rawStress + 10; 

                // Recalculate balanced total with Stress Bias
                const total = rawZen + biasedStress || 1; 
                const stressVal = Math.min(100, Math.round((biasedStress / total) * 100));
                const zenVal = 100 - stressVal;

                return (
                  <>
                    <StatCard icon={<Brain size={16}/>} title="Zen Level" value={`${zenVal}%`} color="#2dd4bf"/>
                    <StatCard icon={<Zap size={16}/>} title="Stress Level" value={`${stressVal}%`} color="#fb7185"/>
                    <StatCard icon={<Activity size={16}/>} title="Fatigue Level" value={fatigueScore>65?"High":fatigueScore>35?"Moderate":"Low"} color="#fbbf24"/>
                    <StatCard icon={<ShieldCheck size={16}/>} title="Burnout Risk" value={burnoutScore>70?"Critical":burnoutScore>40?"Elevated":"Low"} color="#a855f7"/>
                    <div className="stat-card wellness-advice">
                      <h3>Insights</h3>
                      <p>{(() => {
                        if (burnoutScore > 65) return "CRITICAL BURNOUT: Immediate system disengagement and rest required. Cortisol levels high.";
                        if (fatigueScore > 60) return "HIGH FATIGUE: Vision and vocal focus are drooping. Hydration and movement recommended.";
                        if (stressVal > 50) return "ELEVATED STRESS: High autonomic arousal detected. Prioritize 4-7-8 breathing.";
                        if (zenVal > 70) return "OPTIMAL FLOW: You are in a high-performance Zen state. Creativity is peak.";
                        return "SYSTEM STABILIZING: Behavioral metrics are within normal clinical ranges.";
                      })()}</p>
                    </div>
                  </>
                );
              })()}
            </div>
          ) : (
            <>
              {results.length > 1 && (
                <div className="face-gallery">
                  <h3>Detected Faces ({results.length})</h3>
                  <div className="gallery-grid">
                    {results.map((face,idx) => (
                      <div key={idx} className={`gallery-item ${selectedFaceIndex===idx?"active":""}`} onClick={() => setSelectedFaceIndex(idx)}>
                        <div className="face-avatar">{face.dominant_emotion.charAt(0).toUpperCase()}</div>
                        <span>Face {idx+1}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <StatCard icon={<Smile size={20}/>} title="Dominant Emotion"
                value={results[selectedFaceIndex]?.dominant_emotion||"Detecting..."}
                color="#818cf8"/>
              <StatCard icon={<Calendar size={20}/>} title="Estimated Age"
                value={results[selectedFaceIndex]?.age?`${Math.round(results[selectedFaceIndex].age)} years`:"Detecting..."}
                color="#fb7185"/>

              {/* Attention Card */}
              <motion.div className="stat-card attention-card" initial={{ opacity:0,x:20 }} animate={{ opacity:1,x:0 }}>
                <div style={{ display:"flex",alignItems:"center",gap:"10px",marginBottom:"14px" }}>
                  <Activity size={20} style={{ color:"#00e5a0" }}/>
                  <h3 style={{ margin:0,fontSize:"0.9rem",textTransform:"uppercase",letterSpacing:"1px",color:"var(--text-muted)" }}>Behavioral Metrics</h3>
                </div>
                <div className="behavior-grid">
                  <BehaviorMetric label="Gaze Posture" value={lookDirection} ok={lookDirection==="Forward"} warn={lookDirection!=="Forward"} icon={lookDirection!=="Forward"?"↔️":"🎯"}/>
                  <BehaviorMetric label="Away Timer" value={awayTimeStr} ok={awayTimeStr==="0s"} warn={awayTimeStr!=="0s"} icon="⏱️"/>
                  <BehaviorMetric label="Focus Score"   value={`${attentionScore}%`} ok={attentionScore>60} warn={attentionScore<40&&attentionScore>0} icon="🧠"/>
                </div>
                <div className="behavior-grid" style={{ marginTop:"10px", borderTop:"1px solid rgba(255,255,255,0.1)", paddingTop:"10px" }}>
                  <BehaviorMetric label="Drowsiness" value={isSleepy?"Sleepy":"Awake"} ok={!isSleepy} warn={isSleepy} icon="💤"/>
                  <BehaviorMetric label="Blink Count" value={`${blinkCount}`} ok={true} icon="👁️"/>
                  <BehaviorMetric label="Yawn Status" value={isYawning?"Yawning":"Normal"} ok={!isYawning} warn={isYawning} icon="🥱"/>
                </div>
                {voiceMetrics.isRecording && (
                  <>
                    <div className="behavior-grid" style={{ marginTop:"10px", borderTop:"1px solid rgba(255,255,255,0.1)", paddingTop:"10px" }}>
                      <BehaviorMetric label="Voice Pitch" value={`${voiceMetrics.pitch}`} ok={true} icon="🎵"/>
                      <BehaviorMetric label="Speaking Rate" value={`${voiceMetrics.wpm}WPM`} ok={voiceMetrics.wpm>100} icon="🗣️"/>
                      <BehaviorMetric label="Interruptions" value={`${voiceMetrics.pauses}`} ok={voiceMetrics.pauses<5} warn={voiceMetrics.pauses>10} icon="🛑"/>
                    </div>
                    <div className="behavior-grid" style={{ marginTop:"8px" }}>
                      <BehaviorMetric label="Vocal Intensity" value={`${voiceMetrics.intensity}%`} ok={voiceMetrics.intensity>30} icon="🔊"/>
                      <BehaviorMetric label="Vocal Jitter" value={`${voiceMetrics.jitter}%`} ok={voiceMetrics.jitter<20} warn={voiceMetrics.jitter>35} icon="〰️"/>
                      <BehaviorMetric label="Vocal Shimmer" value={`${voiceMetrics.shimmer}%`} ok={voiceMetrics.shimmer<25} warn={voiceMetrics.shimmer>45} icon="📈"/>
                    </div>
                  </>
                )}
                <div style={{ marginTop:"12px" }}>
                  <div style={{ display:"flex",justifyContent:"space-between",fontSize:"0.75rem",color:"var(--text-muted)",marginBottom:"4px" }}>
                    <span>Attention Score</span><span>{attentionScore}%</span>
                  </div>
                  <div className="emotion-bar">
                    <motion.div className="emotion-progress" animate={{ width:`${attentionScore}%` }}
                      style={{ background: attentionScore>60?"#00e5a0":attentionScore>35?"#fbbf24":"#ef4444" }}/>
                  </div>
                </div>

                {voiceMetrics.isRecording && (
                  <div style={{ marginTop:"12px" }}>
                    <div style={{ display:"flex",justifyContent:"space-between",fontSize:"0.75rem",color:"var(--text-muted)",marginBottom:"4px" }}>
                      <span>Stress in Voice</span><span>{voiceMetrics.stress}%</span>
                    </div>
                    <div className="emotion-bar">
                      <motion.div className="emotion-progress" animate={{ width:`${voiceMetrics.stress}%` }}
                        style={{ background: voiceMetrics.stress>65?"#ef4444":voiceMetrics.stress>40?"#fbbf24":"#00e5a0" }}/>
                    </div>
                  </div>
                )}
              </motion.div>

              <EmotionBreakdown emotions={results[selectedFaceIndex]?.emotion}/>

              {/* Chat */}
              <div className="stat-card chat-card">
                <div className="card-header" onClick={() => setShowChat(!showChat)} style={{ cursor:"pointer" }}>
                  <div style={{ display:"flex",alignItems:"center",gap:"10px" }}>
                    <MessageSquare size={18} className="text-secondary"/>
                    <h3>DeepMood Buddy</h3>
                  </div>
                  <div style={{ display:"flex",alignItems:"center",gap:"6px" }}>
                    <span style={{ fontSize:"0.7rem",padding:"2px 8px",borderRadius:"99px",
                      background:MOOD_COLORS[currentEmotion]?.bg,
                      color:MOOD_COLORS[currentEmotion]?.primary,
                      border:`1px solid ${MOOD_COLORS[currentEmotion]?.primary}` }}>
                      {currentEmotion}
                    </span>
                    <Sparkles size={16}/>
                  </div>
                </div>
                <AnimatePresence>
                  {showChat && (
                    <motion.div initial={{ height:0,opacity:0 }} animate={{ height:"auto",opacity:1 }} exit={{ height:0,opacity:0 }} className="chat-container-inner">
                      <div className="chat-messages" ref={scrollRef}>
                        {chatHistory.map((msg,i) => (
                          <div key={i} className={`message-bubble ${msg.role.toLowerCase()}`}>
                            <div className="message-content">{msg.text}</div>
                          </div>
                        ))}
                        {isChatLoading && <div className="message-bubble buddy loading"><Loader2 className="animate-spin" size={14}/></div>}
                      </div>
                      <form onSubmit={sendChatMessage} className="chat-input-area">
                        <input type="text" placeholder={`Talk to your buddy (feeling ${currentEmotion})...`}
                          value={chatMessage} onChange={e => setChatMessage(e.target.value)}/>
                        <button type="submit" disabled={isChatLoading}><Send size={16}/></button>
                      </form>
                    </motion.div>
                  )}
                </AnimatePresence>
              </div>
            </>
          )}
        </div>
      </main>

      <footer className="footer">
        <ShieldCheck size={16}/>
        <span>Powered by DeepFace &amp; FastAPI</span>
        <span style={{ marginLeft:"auto",color:"#475569",fontSize:"0.75rem" }}>
          Session: <Clock size={12} style={{ display:"inline",verticalAlign:"middle" }}/> {Math.floor((Date.now()-sessionStart)/60000)}m
        </span>
      </footer>

      {/* SOS Modal */}
      <AnimatePresence>
        {showSOSModal && (
          <motion.div className="modal-backdrop" initial={{ opacity:0 }} animate={{ opacity:1 }} exit={{ opacity:0 }}>
            <motion.div className="sos-modal" initial={{ scale:0.8,opacity:0 }} animate={{ scale:1,opacity:1 }} exit={{ scale:0.8,opacity:0 }}>
              <button className="modal-close" onClick={() => setShowSOSModal(false)}><X size={20}/></button>
              <div className="sos-header">
                <span className="sos-icon-big">🆘</span>
                <h2>You're Not Alone</h2>
                <p>Reaching out is a sign of strength. Here are immediate resources:</p>
              </div>
              <div className="crisis-list">
                {CRISIS_RESOURCES.map((r,i) => (
                  <div key={i} className="crisis-item">
                    <span className="crisis-icon">{r.icon}</span>
                    <div>
                      <div className="crisis-name">{r.name}</div>
                      <div className="crisis-contact">{r.contact}</div>
                    </div>
                  </div>
                ))}
              </div>
              <div className="breathing-box">
                <span>🫁</span>
                <div>
                  <strong>Quick Grounding:</strong> Breathe in for 4 seconds, hold 4, out for 6.
                  <br/>You are safe. This feeling will pass.
                </div>
              </div>
              <button className="sos-close-btn" onClick={() => setShowSOSModal(false)}>
                I'm okay, close this
              </button>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Counselor Dashboard */}
      <AnimatePresence>
        {showDashboard && (
          <motion.div className="modal-backdrop" initial={{ opacity:0 }} animate={{ opacity:1 }} exit={{ opacity:0 }}>
            <motion.div className="dashboard-modal" initial={{ y:60,opacity:0 }} animate={{ y:0,opacity:1 }} exit={{ y:60,opacity:0 }}>
              <div className="dashboard-header">
                <div style={{ display:"flex",alignItems:"center",gap:"12px" }}>
                  <LayoutDashboard size={22} style={{ color:"#818cf8" }}/>
                  <h2>Counselor Dashboard</h2>
                </div>
                <button className="modal-close" onClick={() => setShowDashboard(false)}><X size={22}/></button>
              </div>

              {/* Quick stats row */}
              <div className="dash-stats-row">
                <div className="dash-stat"><span className="dash-stat-val">{fullHistory.length}</span><span className="dash-stat-label">Scans</span></div>
                <div className="dash-stat"><span className="dash-stat-val">{attentionScore}%</span><span className="dash-stat-label">Attention</span></div>
                <div className="dash-stat"><span className="dash-stat-val">{sosEvents.length}</span><span className="dash-stat-label" style={{ color:sosEvents.length?"#ef4444":"inherit" }}>SOS Events</span></div>
                <div className="dash-stat"><span className="dash-stat-val">{currentEmotion}</span><span className="dash-stat-label">Current Mood</span></div>
                <div className="dash-stat"><span className="dash-stat-val">{dashboardData?.avg_attention??"-"}%</span><span className="dash-stat-label">Avg Attn (Server)</span></div>
              </div>

              {/* Therapist Insights Generator */}
              <div className="dash-section" style={{ background:"rgba(129, 140, 248, 0.1)", border:"1px solid rgba(129, 140, 248, 0.3)", borderRadius:"16px", padding:"16px", marginTop:"12px" }}>
                <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center", marginBottom:"12px" }}>
                   <h3 style={{ margin:0, color:"#818cf8", display:"flex", alignItems:"center", gap:"8px" }}><Brain size={18}/> AI Clinical Insights</h3>
                   <button onClick={generateInsights} disabled={isGeneratingInsights} className="nav-btn" style={{ background:"#818cf8", color:"#fff", borderColor:"#818cf8" }}>
                     {isGeneratingInsights ? <Loader2 size={16} className="animate-spin"/> : <Sparkles size={16}/>} Generate Insights
                   </button>
                </div>
                {aiInsights && (
                  <div className="ai-insights-box">
                     {aiInsights.split('\n').map((line, i) => (
                       <p key={i} style={{ margin:"4px 0", fontSize:"0.9rem", color:"#e2e8f0" }}>{line}</p>
                     ))}
                  </div>
                )}
              </div>

              <div className="dash-body">
                {/* Attention timeline */}
                <div className="dash-section">
                  <h3><Activity size={16}/> Attention Timeline</h3>
                  <ResponsiveContainer width="100%" height={160}>
                    <AreaChart data={attentionHistory}>
                      <defs>
                        <linearGradient id="attnGrad" x1="0" y1="0" x2="0" y2="1">
                          <stop offset="5%"  stopColor="#00e5a0" stopOpacity={0.3}/>
                          <stop offset="95%" stopColor="#00e5a0" stopOpacity={0}/>
                        </linearGradient>
                      </defs>
                      <XAxis dataKey="time" hide/>
                      <YAxis domain={[0,100]} hide/>
                      <Tooltip contentStyle={{ background:"#1e293b",border:"none",borderRadius:"8px",fontSize:"11px" }}/>
                      <Area type="monotone" dataKey="attention" stroke="#00e5a0" fill="url(#attnGrad)" strokeWidth={2} isAnimationActive={false}/>
                      <Area type="monotone" dataKey="eyeContact" stroke="#818cf8" fill="transparent" strokeWidth={1} strokeDasharray="3 3" isAnimationActive={false}/>
                    </AreaChart>
                  </ResponsiveContainer>
                </div>

                {/* Emotion distribution */}
                <div className="dash-section">
                  <h3><Smile size={16}/> Emotion Distribution (Session)</h3>
                  {(() => {
                    const counts = {};
                    fullHistory.forEach(h => { counts[h.dominant_emotion]=(counts[h.dominant_emotion]||0)+1; });
                    const data = Object.entries(counts).map(([e,c])=>({ emotion:e,count:c }));
                    return data.length > 0 ? (
                      <ResponsiveContainer width="100%" height={140}>
                        <BarChart data={data} margin={{ top:4,right:10,left:-20,bottom:4 }}>
                          <XAxis dataKey="emotion" tick={{ fontSize:11,fill:"#94a3b8" }}/>
                          <YAxis tick={{ fontSize:11,fill:"#94a3b8" }}/>
                          <Tooltip contentStyle={{ background:"#1e293b",border:"none",borderRadius:"8px",fontSize:"11px" }}/>
                          <Bar dataKey="count" radius={[6,6,0,0]}>
                            {data.map((d,i) => <Cell key={i} fill={MOOD_COLORS[d.emotion]?.primary||EMOTION_BAR_COLORS[i%7]}/>)}
                          </Bar>
                        </BarChart>
                      </ResponsiveContainer>
                    ) : <p style={{ color:"#475569",fontSize:"0.85rem",marginTop:"8px" }}>No data yet — session scanning in progress.</p>;
                  })()}
                </div>

                {/* SOS Log */}
                <div className="dash-section">
                  <h3><AlertTriangle size={16} style={{ color:"#ef4444" }}/> SOS Events</h3>
                  {sosEvents.length === 0
                    ? <p style={{ color:"#475569",fontSize:"0.85rem" }}>No SOS events this session — great!</p>
                    : <div className="sos-log">
                        {sosEvents.map((ev,i) => (
                          <div key={i} className="sos-log-item">
                            <span className="sos-log-time">{ev.timestamp}</span>
                            <span className="sos-log-emotion">{ev.emotion}</span>
                            <span className="sos-log-attn">Attn: {ev.attention}%</span>
                          </div>
                        ))}
                      </div>
                  }
                </div>

                {/* Notes */}
                <div className="dash-section">
                  <h3><FileText size={16}/> Session Notes</h3>
                  <textarea
                    className="session-notes"
                    placeholder="Add observations about this session..."
                    value={sessionNotes}
                    onChange={e => setSessionNotes(e.target.value)}
                    rows={4}
                  />
                </div>
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
      
      {/* Journal Modal */}
      <AnimatePresence>
        {showJournal && (
          <motion.div className="modal-backdrop" initial={{ opacity:0 }} animate={{ opacity:1 }} exit={{ opacity:0 }}>
            <motion.div className="dashboard-modal" initial={{ y:60,opacity:0 }} animate={{ y:0,opacity:1 }} exit={{ y:60,opacity:0 }} style={{ maxWidth: '600px' }}>
              <div className="dashboard-header">
                <div style={{ display:"flex",alignItems:"center",gap:"12px" }}>
                  <BookOpen size={22} style={{ color:"#34d399" }}/>
                  <h2>Mood Journal</h2>
                </div>
                <button className="modal-close" onClick={() => setShowJournal(false)}><X size={22}/></button>
              </div>
              <div className="dash-body">
                <div className="dash-section" style={{ background:"rgba(52, 211, 153, 0.05)", border:"1px solid rgba(52, 211, 153, 0.2)", borderRadius:"16px", padding:"16px", marginBottom:"20px" }}>
                  <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center", marginBottom:"10px" }}>
                    <h3 style={{ margin:0, color:"#34d399", display:"flex", alignItems:"center", gap:"8px" }}><PenTool size={16}/> New Entry</h3>
                    <div style={{ display:"flex", gap:"8px" }}>
                      <button type="button" onClick={()=>handleAIAssist("grammar")} disabled={isJournalAssisting || !journalNote.trim()} className="nav-btn" style={{ fontSize:"0.75rem", padding:"4px 8px" }}>
                        {isJournalAssisting ? <Loader2 size={12} className="animate-spin"/> : <Wand2 size={12}/>} Auto Correct
                      </button>
                      <button type="button" onClick={()=>handleAIAssist("expand")} disabled={isJournalAssisting || !journalNote.trim()} className="nav-btn" style={{ fontSize:"0.75rem", padding:"4px 8px" }}>
                        {isJournalAssisting ? <Loader2 size={12} className="animate-spin"/> : <Sparkles size={12}/>} Expand
                      </button>
                      <button type="button" onClick={()=>handleAIAssist("suggest")} disabled={isJournalAssisting} className="nav-btn" style={{ fontSize:"0.75rem", padding:"4px 8px" }}>
                        {isJournalAssisting ? <Loader2 size={12} className="animate-spin"/> : <Lightbulb size={12}/>} Suggest
                      </button>
                    </div>
                  </div>
                  {journalSuggestion && (
                    <div style={{ background:"rgba(251, 191, 36, 0.1)", border:"1px solid rgba(251, 191, 36, 0.3)", padding:"12px", borderRadius:"8px", marginBottom:"10px", color:"#fbbf24", fontSize:"0.85rem", display:"flex", justifyContent:"space-between", alignItems:"flex-start" }}>
                      <div>{journalSuggestion.split('\n').map((l,i) => <p key={i} style={{ margin:"2px 0" }}>{l}</p>)}</div>
                      <button onClick={()=>setJournalSuggestion(null)} style={{ background:"none", border:"none", color:"#fbbf24", cursor:"pointer" }}><X size={14}/></button>
                    </div>
                  )}
                  <form onSubmit={saveJournal}>
                    <textarea 
                      placeholder="How are you feeling right now? Reflect on your session..."
                      value={journalNote}
                      onChange={(e) => setJournalNote(e.target.value)}
                      style={{ width:"100%", padding:"12px", borderRadius:"10px", background:"rgba(0,0,0,0.3)", border:"1px solid rgba(255,255,255,0.1)", color:"#fff", minHeight:"80px", outline:"none", boxSizing:"border-box" }}
                    />
                    <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center", marginTop:"10px" }}>
                      <span style={{ fontSize:"0.8rem", color:"var(--text-muted)", display:"flex", alignItems:"center", gap:"6px" }}>Auto-detected emotion: <span className="emotion-pill" style={{ background: MOOD_COLORS[currentEmotion]?.bg||"#334155", color: MOOD_COLORS[currentEmotion]?.primary||"#f8fafc" }}>{currentEmotion}</span></span>
                      <button type="submit" className="nav-btn" style={{ background:"#34d399", color:"#1e293b", border:"none" }} disabled={!journalNote.trim()}>Save Reflection</button>
                    </div>
                  </form>
                </div>
                
                <div style={{ display:"flex", justifyContent:"space-between", alignItems:"center", marginBottom:"10px" }}>
                <h3 style={{ margin:0, color:"var(--text-muted)", fontSize:"0.9rem", textTransform:"uppercase", letterSpacing:"1px" }}>Previous Entries</h3>
                  <button onClick={exportJournalToCSV} disabled={journalEntries.length===0} className="nav-btn" style={{ fontSize:"0.75rem", padding:"4px 8px" }}><Download size={12}/> Export CSV</button>
                </div>
                <div style={{ display:"flex", flexDirection:"column", gap:"10px", maxHeight:"300px", overflowY:"auto", paddingRight:"8px" }}>
                  {journalEntries.length === 0 ? (
                    <p style={{ color:"#475569", fontSize:"0.9rem", textAlign:"center", padding:"20px 0" }}>No journal entries yet.</p>
                  ) : (
                    journalEntries.map((e, i) => (
                      <div key={i} style={{ background:"rgba(255,255,255,0.03)", border:"1px solid rgba(255,255,255,0.05)", borderRadius:"12px", padding:"12px" }}>
                        <div style={{ display:"flex", justifyContent:"space-between", marginBottom:"6px" }}>
                          <span style={{ fontSize:"0.75rem", color:"var(--text-muted)" }}>{e.timestamp}</span>
                          <span className="emotion-pill" style={{ background: MOOD_COLORS[e.emotion]?.bg||"#334155", color: MOOD_COLORS[e.emotion]?.primary||"#f8fafc" }}>{e.emotion}</span>
                        </div>
                        <p style={{ margin:0, fontSize:"0.9rem", color:"#e2e8f0", lineHeight:"1.4" }}>{e.note}</p>
                      </div>
                    ))
                  )}
                </div>
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Support Finder Modal */}
      <AnimatePresence>
        {showSupport && (
          <motion.div className="modal-backdrop" initial={{ opacity:0 }} animate={{ opacity:1 }} exit={{ opacity:0 }}>
            <motion.div className="support-modal" initial={{ y:60, opacity:0 }} animate={{ y:0, opacity:1 }} exit={{ y:60, opacity:0 }}>
              <div className="support-header">
                <div style={{ display:"flex", alignItems:"center", gap:"12px" }}>
                  <Heart size={22} style={{ color:"#60a5fa" }}/>
                  <h2>Mental Health Support Finder</h2>
                </div>
                <button className="modal-close" onClick={() => setShowSupport(false)}><X size={22}/></button>
              </div>

              <div className="support-search-area">
                <form onSubmit={searchSupport} className="support-input-wrapper">
                  <input 
                    type="text" 
                    placeholder="E.g., I'm feeling anxious and low. Find help near me."
                    value={supportQuery}
                    onChange={(e) => setSupportQuery(e.target.value)}
                  />
                  <button type="submit" className="nav-btn" style={{ background:"var(--primary)", border:"none" }} disabled={isSupportSearching}>
                    {isSupportSearching ? <Loader2 size={18} className="animate-spin"/> : <Search size={18}/>}
                  </button>
                </form>
                <div className="location-status">
                  <MapPin size={14} style={{ color: userLocation.active ? "#34d399" : "#ef4444" }}/>
                  <span>{userLocation.active ? "Using your exact GPS location" : "GPS Location required to find local support"}</span>
                </div>
              </div>

              <div className="support-results-list">
                {!supportResults && !isSupportSearching && (
                  <div style={{ textAlign:"center", padding:"2rem", color:"var(--text-muted)" }}>
                    <Activity size={48} style={{ opacity:0.2, marginBottom:"1rem" }}/>
                    <p>Enter your concerns above to find the most suitable support options near you.</p>
                  </div>
                )}

                {supportResults && (
                  <>
                    {supportResults.is_crisis && (
                      <div className="crisis-alert-msg">
                        🚨 {supportResults.message}
                      </div>
                    )}

                    {supportResults.raw_results.map((res, i) => (
                      <div 
                        key={i} 
                        className={`support-result-card ${res.inside ? 'inside' : ''} ${supportResults.is_crisis && res.type === 'Helpline' ? 'crisis' : ''}`}
                        onClick={() => setSelectedSupport(res)}
                        style={{ cursor: "pointer" }}
                      >
                        <div className="result-header">
                          <h3 className="result-title">{res.name}</h3>
                          <span className="result-type-badge">{res.type}</span>
                        </div>
                        
                         <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: "4px" }}>
                           <span style={{ fontSize: "0.75rem", color: "var(--text-muted)" }}>
                             {typeof res.distance === 'number' ? `${res.distance.toFixed(2)} km` : res.distance}
                           </span>
                           <div className={`campus-tag ${res.inside ? 'inside' : 'outside'}`} style={{ marginTop: 0 }}>
                             {res.inside ? '🏠 VIT' : '📍 Away'}
                           </div>
                        </div>
                      </div>
                    ))}
                  </>
                )}
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Resource Detail Popup */}
      <AnimatePresence>
        {selectedSupport && (
          <motion.div className="modal-backdrop" initial={{ opacity:0 }} animate={{ opacity:1 }} exit={{ opacity:0 }} style={{ zIndex: 1100 }}>
            <motion.div className="support-detail-modal" initial={{ scale:0.9, opacity:0 }} animate={{ scale:1, opacity:1 }} exit={{ scale:0.9, opacity:0 }}>
              <button className="modal-close" onClick={() => setSelectedSupport(null)} style={{ top: "1.5rem", right: "1.5rem" }}><X size={24}/></button>
              
              <div className="detail-hero" style={{ background: selectedSupport.inside ? "rgba(52, 211, 153, 0.1)" : "rgba(96, 165, 250, 0.1)" }}>
                <span className="detail-icon-big">{selectedSupport.type === 'Psychiatrist' ? '👨‍⚕️' : selectedSupport.type === 'Helpline' ? '📞' : '🧠'}</span>
                <h2 className="detail-name">{selectedSupport.name}</h2>
                <span className="detail-type-badge">{selectedSupport.type}</span>
              </div>

              <div className="detail-body">
                <div className="detail-grid">
                  <div className="detail-box">
                    <span className="detail-label">📍 Distance</span>
                    <span className="detail-value">{typeof selectedSupport.distance === 'number' ? `${selectedSupport.distance.toFixed(2)} km` : selectedSupport.distance}</span>
                  </div>
                  <div className="detail-box">
                    <span className="detail-label">📞 Contact</span>
                    <span className="detail-value">{selectedSupport.contact}</span>
                  </div>
                  <div className="detail-box">
                    <span className="detail-label">✉️ Email (Click to Mail)</span>
                    <a 
                      href={`https://mail.google.com/mail/?view=cm&fs=1&to=${selectedSupport.email}`} 
                      target="_blank" 
                      rel="noopener noreferrer"
                      className="detail-value" 
                      style={{ color: "var(--primary)", textDecoration: "underline" }}
                    >
                      {selectedSupport.email}
                    </a>
                  </div>
                  <div className="detail-box">
                    <span className="detail-label">🏘️ Address (Click for Maps)</span>
                    <a 
                      href={`https://www.google.com/maps/search/?api=1&query=${encodeURIComponent(selectedSupport.location)}`} 
                      target="_blank" 
                      rel="noopener noreferrer"
                      className="detail-value"
                      style={{ color: "#fff", textDecoration: "underline" }}
                    >
                      {selectedSupport.location}
                    </a>
                  </div>
                </div>

                <div className="detail-suitability">
                   <h3>✨ Why this may help:</h3>
                   <p>{selectedSupport.reason}</p>
                </div>

                <div className="detail-campus-status" style={{ borderTop: "1px solid rgba(255,255,255,0.05)", paddingTop: "1.5rem", marginTop: "1.5rem", display: "flex", justifyContent: "center" }}>
                   <div className={`campus-tag ${selectedSupport.inside ? 'inside' : 'outside'}`} style={{ fontSize: "1rem", padding: "8px 20px" }}>
                     {selectedSupport.inside ? '🏠 Inside VIT Campus' : '📍 Outside Campus'}
                   </div>
                </div>

                <button className="action-button-main" onClick={() => setSelectedSupport(null)} style={{ marginTop: "2rem", width: "100%", background: "var(--primary)" }}>
                  Got it, thank you
                </button>
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}

// ─── Sub-components ──────────────────────────────────────────────────────────

function StatCard({ icon, title, value, color }) {
  return (
    <motion.div className="stat-card" initial={{ opacity:0,x:20 }} animate={{ opacity:1,x:0 }}>
      <div style={{ display:"flex",alignItems:"center",gap:"10px",marginBottom:"12px" }}>
        <div style={{ color }}>{icon}</div>
        <h3>{title}</h3>
      </div>
      <div className="stat-value" style={{ color }}>
        {String(value).charAt(0).toUpperCase() + String(value).slice(1)}
      </div>
    </motion.div>
  );
}

function AttentionPill({ icon, label, active, color, warn }) {
  return (
    <div className={`attn-pill ${active?"attn-on":""} ${warn&&active?"attn-warn":""}`}>
      <span>{icon}</span>
      <span style={{ color: active?(warn?"#fbbf24":color):"#475569" }}>{label}</span>
      <span className={`attn-dot ${active?"dot-on":""}`} style={{ background: active?(warn?"#fbbf24":color):"#334155" }}/>
    </div>
  );
}

function BehaviorMetric({ icon, label, value, ok, warn }) {
  const color = ok ? "#00e5a0" : warn ? "#fbbf24" : "#94a3b8";
  return (
    <div className="behavior-metric">
      <span style={{ fontSize:"1.2rem" }}>{icon}</span>
      <span className="bm-label">{label}</span>
      <span className="bm-value" style={{ color }}>{value}</span>
    </div>
  );
}

function EmotionBreakdown({ emotions }) {
  if (!emotions) return null;
  const sorted = Object.entries(emotions).sort(([,a],[,b])=>b-a).slice(0,4);
  return (
    <motion.div className="stat-card" initial={{ opacity:0,x:20 }} animate={{ opacity:1,x:0 }} transition={{ delay:0.2 }}>
      <h3>Confidence Levels</h3>
      <div style={{ display:"flex",flexDirection:"column",gap:"12px" }}>
        {sorted.map(([emotion,value]) => (
          <div key={emotion}>
            <div style={{ display:"flex",justifyContent:"space-between",fontSize:"0.8rem",marginBottom:"4px" }}>
              <span>{emotion.toUpperCase()}</span><span>{value.toFixed(1)}%</span>
            </div>
            <div className="emotion-bar">
              <motion.div className="emotion-progress" initial={{ width:0 }} animate={{ width:`${value}%` }}/>
            </div>
          </div>
        ))}
      </div>
    </motion.div>
  );
}
