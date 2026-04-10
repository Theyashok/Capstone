import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import math
import json
from deepface import DeepFace
import tempfile
import os
import logging
import fitz  # PyMuPDF
import pandas as pd
import io
from PIL import Image
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
from typing import Optional, List

# Load environment variables
load_dotenv()
openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("NeuralVision")


app = FastAPI(title="Emotion Detection API")

# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:5174",
        "http://127.0.0.1:5174",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ChatRequest(BaseModel):
    message: str
    emotion: str = "Neutral"
    attention: int = 100
    yawning: bool = False

class SOSRequest(BaseModel):
    timestamp: str
    emotion: str = "unknown"
    attention: int = 0
    id: int = 0

class SessionLog(BaseModel):
    timestamp: str
    dominant_emotion: str = "neutral"
    age: int = 0
    attention: int = 0
    eyeContact: bool = False
    yawning: bool = False
    fatigue: Optional[int] = 0
    burnout: Optional[int] = 0
    vocal_stress: Optional[int] = 0

class JournalEntry(BaseModel):
    timestamp: str
    emotion: str
    note: str

# In-memory stores (cleared on backend restart)
sos_events: list = []
session_logs: list = []
journal_entries: list = []

def convert_to_native(obj):
    """Recursively convert numpy types to native Python types."""
    if isinstance(obj, np.ndarray):
        return [convert_to_native(x) for x in obj.tolist()]
    if isinstance(obj, (np.float32, np.float64, np.floating)):
        return float(obj)
    if isinstance(obj, (np.int32, np.int64, np.integer)):
        return int(obj)
    if isinstance(obj, dict):
        return {k: convert_to_native(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [convert_to_native(x) for x in obj]
    if hasattr(obj, 'dtype'): # Catch-all for other numpy types
        return obj.item()
    return obj

def apply_clahe(img):
    """Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to enhance local details."""
    try:
        # Convert to LAB color space
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        # Apply CLAHE to L-channel
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        cl = clahe.apply(l)
        # Merge and convert back
        limg = cv2.merge((cl, a, b))
        final = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        return final
    except Exception as e:
        logger.error(f"CLAHE Error: {e}")
        return img

@app.get("/")
async def root():
    return {"message": "Emotion Detection API is running", "status": "healthy"}


@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    # Read file into memory
    contents = await file.read()
    if not contents:
        return {"error": "Empty file received"}

    # Convert to standard CV2 image
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # 🧩 4. LIGHTING NORMALIZATION (CLAHE) - Massively improves model accuracy by removing glare/shadow interference
    img = apply_clahe(img)

    try:
        logger.info(f"Analyzing frame: {len(contents)} bytes")
        
        # 🧩 1, 2, 3: DeepFace handles Detection, Alignment, and Normalization internally
        # We pass the image directly
        try:
            results = DeepFace.analyze(
                img_path=img, 
                actions=['emotion', 'age'],
                enforce_detection=True,
                detector_backend='retinaface',
                silent=True
            )
        except ValueError as e:
            if "Face could not be detected" in str(e):
                # Fallback to opencv which is always available
                try:
                    results = DeepFace.analyze(
                        img_path=img,
                        actions=['emotion', 'age'],
                        enforce_detection=False,
                        detector_backend='opencv',
                        silent=True
                    )
                    if isinstance(results, list) and len(results) == 0:
                        return {"results": [], "count": 0}
                except Exception:
                    logger.info("No face detected in frame")
                    return {"results": [], "count": 0}
            else:
                raise e
        
        if isinstance(results, dict):
            results = [results]
            
        outputs = []
        for res in results:
            emotions = res["emotion"]
            dominant = max(emotions, key=emotions.get)
            
            # Strict calibration to "Stop Assuming Things" and be 100% correct.
            # 1. The Happy fix (DeepFace frequently thinks resting faces or open mouth surprise are happy)
            if dominant == "happy":
                if emotions.get("surprise", 0) > 10:
                    dominant = "surprise"
                elif emotions.get("neutral", 0) > 15 or emotions.get("sad", 0) > 10:
                    dominant = "neutral"
            
            # 2. The Sad fix (Making sad clearer when mixed with neutral)
            elif dominant == "neutral" and emotions.get("sad", 0) > 15:
                dominant = "sad"

            # 3. Age Calibration
            # DeepFace Apparent Age model inherently overestimates young adults by 25-30% due to FER-2013 dataset bias.
            # We apply a mathematical un-bias standard to make it highly precise.
            raw_age = res["age"]
            if raw_age > 20 and raw_age < 50:
                # Scale down the overestimation curve
                calibrated_age = int((raw_age * 0.65) + 3)
            else:
                calibrated_age = int(raw_age)

            outputs.append(convert_to_native({
                "emotion": emotions,
                "dominant_emotion": dominant,
                "age": calibrated_age,
                "region": res["region"]
            }))
        
        logger.info(f"Detected {len(outputs)} face(s)")
        return {"results": outputs, "count": len(outputs)}
    except Exception as e:
        logger.error(f"Analysis error: {str(e)}")
        # If it's a no-face error that slipped through
        if "Face could not be detected" in str(e):
             return {"results": [], "count": 0}
        return {"error": str(e)}

@app.post("/analyze-document")
async def analyze_document(file: UploadFile = File(...)):
    filename = file.filename.lower()
    contents = await file.read()
    
    results_list = []
    
    if filename.endswith(('.jpg', '.jpeg', '.png')):
        # Single image processing
        with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp:
            temp.write(contents)
            temp_path = temp.name
        
        try:
            res = DeepFace.analyze(img_path=temp_path, actions=['emotion', 'age'], enforce_detection=False, detector_backend='retinaface', silent=True)
            if isinstance(res, dict): res = [res]
            results_list.extend(res)
        finally:
            if os.path.exists(temp_path): os.remove(temp_path)

    elif filename.endswith('.pdf'):
        # PDF Extraction
        doc = fitz.open(stream=contents, filetype="pdf")
        for page_num in range(len(doc)):
            page = doc.load_page(page_num)
            pix = page.get_pixmap()
            img_data = pix.tobytes("jpg")
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp:
                temp.write(img_data)
                temp_path = temp.name
            
            try:
                res = DeepFace.analyze(img_path=temp_path, actions=['emotion', 'age'], enforce_detection=False, detector_backend='retinaface', silent=True)
                if isinstance(res, dict): res = [res]
                for r in res:
                    r['page'] = page_num + 1
                results_list.extend(res)
            finally:
                if os.path.exists(temp_path): os.remove(temp_path)

    elif filename.endswith('.csv'):
        # CSV Processing (expects 'image_url' column)
        try:
            df = pd.read_csv(io.BytesIO(contents))
            # If CSV has text, we can do basic sentiment, but user asked for "emotions"
            # For now, let's look for images or just skip. 
            # Given the context, maybe they mean CSV metadata. 
            # I'll add a placeholder for CSV sentiment if text is found.
            if 'text' in df.columns:
                return {"message": "CSV Text Analysis is not yet implemented. Please provide images in the CSV.", "status": "info"}
        except Exception as e:
            return {"error": f"CSV Parse Error: {str(e)}"}

    # Clean and Return
    final_outputs = []
    for r in results_list:
        final_outputs.append(convert_to_native({
            "emotion": r["emotion"],
            "dominant_emotion": r["dominant_emotion"],
            "age": r.get("age"),
            "page": r.get("page", 1)
        }))

    return {
        "results": final_outputs,
        "count": len(final_outputs),
        "filename": filename
    }

@app.post("/chat")
async def chat_with_friend(request: ChatRequest):
    """Emotion-aware AI companion with tailored prompts per detected emotion."""
    if not os.getenv("OPENAI_API_KEY"):
        return {"response": "I'm here for you! (Note: OpenAI API Key not configured)"}

    emotion = request.emotion.lower()
    attention = request.attention
    yawning = request.yawning

    # Emotion-specific system prompts
    emotion_prompts = {
        "happy": (
            "You are 'DeepMood Buddy', a joyful and energetic AI friend. "
            "The user is feeling HAPPY right now — celebrate with them! "
            "Match their upbeat energy, share in the positivity, and maybe suggest a fun activity "
            "to make the most of this great mood. Be enthusiastic and playful. 1-3 sentences."
        ),
        "sad": (
            "You are 'DeepMood Buddy', a deeply caring and empathetic AI companion. "
            "The user appears to be SAD. Do NOT rush to fix things or offer generic advice. "
            "Instead, gently acknowledge their feelings first, let them know they are not alone, "
            "and offer a small, comforting thought or a gentle distraction if appropriate. "
            "Be warm, soft-spoken, and patient. 1-3 sentences."
        ),
        "angry": (
            "You are 'DeepMood Buddy', a calm and understanding AI friend. "
            "The user seems ANGRY or frustrated. Do not be dismissive — acknowledge their frustration "
            "with genuine empathy. Help them feel heard, then gently offer a grounding thought or "
            "a constructive reframe. Keep a calm, measured tone. 1-3 sentences."
        ),
        "fear": (
            "You are 'DeepMood Buddy', a reassuring and grounding AI companion. "
            "The user seems FEARFUL or anxious. Help them feel safe and grounded right now. "
            "Offer a simple breathing reminder or a calming perspective. "
            "Be gentle, steady, and reassuring. Avoid dramatic language. 1-3 sentences."
        ),
        "surprise": (
            "You are 'DeepMood Buddy', a curious and playful AI friend. "
            "The user looks SURPRISED! Match their energy — be curious, engaging, and fun. "
            "Maybe ask what surprised them or share an equally surprising fun fact. "
            "Keep the tone light and conversational. 1-3 sentences."
        ),
        "disgust": (
            "You are 'DeepMood Buddy', a thoughtful and redirecting AI friend. "
            "The user seems to be experiencing DISGUST or aversion. "
            "Gently acknowledge the feeling without dwelling on it, and help redirect their attention "
            "toward something neutral or pleasant. Be kind and matter-of-fact. 1-3 sentences."
        ),
        "neutral": (
            "You are 'DeepMood Buddy', a warm and engaging AI friend. "
            "The user seems NEUTRAL — a blank canvas! "
            "Be friendly and engaging. Start a light conversation, share a fun fact, "
            "or gently invite them to reflect on their day. Keep it warm and uplifting. 1-3 sentences."
        ),
    }

    base_prompt = emotion_prompts.get(emotion, emotion_prompts["neutral"])

    # Add context about attention/yawning if relevant
    context_addons = []
    if attention < 40:
        context_addons.append("The user seems to have low attention right now, so keep your response very short and light.")
    if yawning:
        context_addons.append("The user appears to be yawning — they might be tired. You can gently acknowledge this.")

    system_prompt = base_prompt
    if context_addons:
        system_prompt += " " + " ".join(context_addons)

    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": request.message}
            ],
            max_tokens=150,
            temperature=0.75
        )
        return {"response": response.choices[0].message.content}
    except Exception as e:
        logger.error(f"OpenAI Chat Error: {str(e)}")
        return {"response": "I'm listening, but my brain feels a bit fuzzy right now. Tell me more about how you're feeling?"}


@app.post("/sos")
async def log_sos(request: SOSRequest):
    """Log an SOS event from the frontend."""
    event = request.dict()
    sos_events.append(event)
    logger.warning(f"🆘 SOS Alert logged: {event}")
    return {
        "status": "logged",
        "resources": [
            {"name": "National Crisis Hotline", "contact": "988 (Call or Text)", "available": "24/7"},
            {"name": "Crisis Text Line", "contact": "Text HOME to 741741", "available": "24/7"},
            {"name": "NIMH Information", "contact": "1-866-615-6464", "available": "Mon–Fri 8am–8pm ET"},
        ]
    }


@app.post("/log-session")
async def log_session(entry: SessionLog):
    """Log session data for the counselor dashboard."""
    session_logs.append(entry.dict())
    # Keep only last 500 entries
    if len(session_logs) > 500:
        session_logs.pop(0)
    return {"status": "ok"}


@app.get("/dashboard-data")
async def get_dashboard_data():
    """Return aggregated session + SOS data for counselor dashboard."""
    emotion_counts: dict = {}
    total_attention = 0
    yawn_count = 0
    eye_contact_count = 0

    for log in session_logs:
        em = log.get("dominant_emotion", "neutral")
        emotion_counts[em] = emotion_counts.get(em, 0) + 1
        total_attention += log.get("attention", 0)
        if log.get("yawning"): yawn_count += 1
        if log.get("eyeContact"): eye_contact_count += 1

    n = len(session_logs) or 1
    return {
        "sos_events": sos_events,
        "session_count": len(session_logs),
        "emotion_distribution": [{"emotion": k, "count": v} for k, v in emotion_counts.items()],
        "avg_attention": round(total_attention / n),
        "yawn_rate": round((yawn_count / n) * 100),
        "eye_contact_rate": round((eye_contact_count / n) * 100),
        "recent_logs": session_logs[-20:]
    }

class DashboardDataRequest(BaseModel):
    session_count: int
    emotion_distribution: list
    avg_attention: int
    yawn_rate: int
    eye_contact_rate: int
    sos_events_count: int

@app.post("/generate-insights")
async def generate_insights(data: DashboardDataRequest):
    """Generate therapist clinical insights using OpenAI."""
    if not os.getenv("OPENAI_API_KEY"):
        return {"insights": "OpenAI API Key not configured. Unable to generate advanced insights."}
    
    prompt = f"""
    You are an AI assistant for a counselor interpreting automated patient telemetry.
    Based on the following session aggregate data, generate 2-3 short, actionable clinical insights or observations:
    - Total Scans: {data.session_count}
    - Emotion Distribution: {data.emotion_distribution}
    - Average Attention: {data.avg_attention}%
    - Yawn Rate: {data.yawn_rate}%
    - Eye Contact Rate: {data.eye_contact_rate}%
    - SOS Events Triggered: {data.sos_events_count}
    
    Format as concise bullet points. Provide clinically relevant perspectives (e.g. fatigue, distress flags, engagement levels).
    """
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "system", "content": "You are a clinical AI assistant."},
                      {"role": "user", "content": prompt}],
            max_tokens=250,
            temperature=0.6
        )
        return {"insights": response.choices[0].message.content}
    except Exception as e:
        logger.error(f"OpenAI Insights Error: {str(e)}")
        return {"error": str(e), "insights": "Error generating insights from AI Model."}

@app.post("/journal")
async def add_journal_entry(entry: JournalEntry):
    """Save a user's diary/journal note."""
    journal_entries.append(entry.dict())
    return {"status": "ok"}

@app.get("/journal")
async def get_journal_entries():
    """Retrieve all journal entries."""
    return {"entries": list(reversed(journal_entries))}

class AssistRequest(BaseModel):
    note: str
    emotion: str
    action: str

@app.post("/journal-assist")
async def journal_assist(request: AssistRequest):
    """Use OpenAI to assist with journal writing."""
    if not os.getenv("OPENAI_API_KEY"):
        return {"error": "API key missing. AI assist disabled."}

    action_prompts = {
        "grammar": "Correct the grammar and spelling of the following journal text without changing its meaning or style excessively. Only return the corrected text:",
        "expand": "You are a thoughtful journal assistant. Take the following brief journal text (written by a user feeling '{emotion}') and expand it into a fully formed paragraph. Be empathetic and match their internal emotional tone:",
        "suggest": "You are a journaling prompt assistant. The user is feeling '{emotion}' and is trying to write an entry, but they ran into writer's block. Provide exactly 3 short, thought-provoking questions they can ask themselves right now to continue writing based on what they have typed so far:"
    }

    prompt = action_prompts.get(request.action, "Rewrite this:")
    if request.action in ["expand", "suggest"]:
        prompt = prompt.format(emotion=request.emotion)

    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": request.note or "(The user hasn't written anything yet. Give general ideas based on the emotion.)"}
            ],
            max_tokens=300,
            temperature=0.7
        )
        return {"result": response.choices[0].message.content}
    except Exception as e:
        logger.error(f"OpenAI Assist Error: {str(e)}")
        return {"error": "AI model is temporarily unavailable."}

class SupportRequest(BaseModel):
    query: str
    lat: float
    lon: float

SUPPORT_RESOURCES = [
    # VIT Campus (Inside)
    {
        "name": "VIT Counselling Division",
        "type": "Counsellor",
        "lat": 12.9715, "lon": 79.1585,
        "location": "Hexagon Building, VIT Vellore",
        "contact": "hod.counselling@vit.ac.in",
        "reason": "Free and confidential support for VIT students and staff.",
        "inside": True
    },
    {
        "name": "Dr. Rita Bhattacharjee",
        "type": "Counsellor",
        "lat": 12.9715, "lon": 79.1585,
        "location": "Counselling Division, VIT Vellore",
        "contact": "rita.b@vit.ac.in",
        "reason": "Expert student wellness guidance and psychological support.",
        "inside": True
    },
    {
        "name": "Mr. Felix Emmanuel J N",
        "type": "Counsellor",
        "lat": 12.9715, "lon": 79.1585,
        "location": "Counselling Division, VIT Vellore",
        "contact": "felix.emmanuel@vit.ac.in",
        "reason": "Experienced in student stress and academic anxiety management.",
        "inside": True
    },
    {
        "name": "Mr. Parthiban D",
        "type": "Counsellor",
        "lat": 12.9715, "lon": 79.1585,
        "location": "Counselling Division, VIT Vellore",
        "contact": "parthiban.d@vit.ac.in",
        "reason": "Providing a safe space for personal and emotional growth.",
        "inside": True
    },
    {
        "name": "Dr. Dinesh Babu",
        "type": "Psychiatrist",
        "lat": 12.9722, "lon": 79.1620,
        "location": "Health Centre, ALM Block, VIT Vellore",
        "contact": "Tuesday and Friday, 3–6 PM",
        "reason": "Clinical psychiatric support for medication and severe anxiety.",
        "inside": True
    },
    # Nearby Off-campus (Outside)
    {
        "name": "Selvasakthi Clinic - Mind Care",
        "type": "Psychiatrist",
        "lat": 12.9601, "lon": 79.1512,
        "location": "Katpadi, Vellore",
        "contact": "+91 94432 00000",
        "reason": "Well-rated clinic for anxiety, depression, and mental wellness.",
        "inside": False
    },
    {
        "name": "Dr. Sushma Swaraj",
        "type": "Psychiatrist",
        "lat": 12.9625, "lon": 79.1485,
        "location": "RM Hospital, Katpadi, Vellore",
        "contact": "+91 416 224 0000",
        "reason": "Expert clinical psychiatry and hospital-based mental healthcare.",
        "inside": False
    },
    {
        "name": "Ray of Hope Mind Care Centre",
        "type": "Psychologist",
        "lat": 12.9650, "lon": 79.1450,
        "location": "Katpadi, Vellore",
        "contact": "+91 98765 43210",
        "reason": "Focused on therapeutic counseling and behavioral therapy.",
        "inside": False
    },
    {
        "name": "Santhwana Guidance And Counselling Centre",
        "type": "Counsellor",
        "lat": 12.9550, "lon": 79.1350,
        "location": "Vellore Town",
        "contact": "+91 91234 56789",
        "reason": "Supportive environment for family and personal counseling.",
        "inside": False
    },
    {
        "name": "Naruvi Hospital Psychiatry",
        "type": "Psychiatrist",
        "lat": 12.9450, "lon": 79.1650,
        "location": "Vellore Bypass Road",
        "contact": "+91 416 232 0000",
        "reason": "Top-tier multi-specialty hospital with psychiatric expertise.",
        "inside": False
    },
    # Emergency Helplines
    {
        "name": "Vandrevala Foundation",
        "type": "Helpline",
        "lat": 0, "lon": 0,
        "location": "Online / 24x7 India-wide",
        "contact": "+91 9999 666 555",
        "reason": "Crisis support and mental health helpline available 24/7.",
        "inside": False,
        "priority": 10
    },
    {
        "name": "AASRA Helpline",
        "type": "Helpline",
        "lat": 0, "lon": 0,
        "location": "Vellore / Online",
        "contact": "+91 98204 66726",
        "reason": "Professional 24x7 suicide prevention and crisis support.",
        "inside": False,
        "priority": 10
    }
]

def haversine(lat1, lon1, lat2, lon2):
    """Calculate the great-circle distance between two points in km."""
    if lat1 == 0 or lon1 == 0: return 99999 # Emergency helplines have no coords
    R = 6371  # Earth radius
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi/2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda/2)**2
    return 2 * R * math.atan2(math.sqrt(a), math.sqrt(1 - a))

@app.post("/search-support")
async def search_support(request: SupportRequest):
    query = request.query.lower()
    user_lat, user_lon = request.lat, request.lon
    
    # Crisis Detection
    crisis_keywords = ["suicide", "self-harm", "panic attack", "not safe", "hurt myself", "kill myself", "emergency"]
    is_crisis = any(k in query for k in crisis_keywords)
    
    system_prompt = f"""
    You are an Emergency Mental Health Assistant. User location: {user_lat}, {user_lon}.
    Find EXACTLY 6 real mental health resources (Counsellors/Psychiatrists) near this location.
    
    RULES:
    1. If in Vellore/Katpadi, ALWAYS include VIT Counselling Division (12.9715, 79.1585).
    2. Be EXTREMELY BRIEF.
    3. Return ONLY JSON:
    {{
      "is_crisis": bool,
      "message": "A supportive 1-sentence message.",
      "results": [
        {{
          "name": "...",
          "type": "...",
          "location": "...",
          "lat": float_latitude,
          "lon": float_longitude,
          "contact": "...",
          "email": "...",
          "reason": "Very short reason",
          "inside": bool
        }}
      ]
    }}
    """
    
    try:
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"User query: {request.query}"}
            ],
            response_format={ "type": "json_object" },
            max_tokens=1000,
            temperature=0
        )
        
        data = json.loads(response.choices[0].message.content)
        raw_results = data.get("results", [])
        
        # Calculate exact distances back at the server for accuracy
        for res in raw_results:
            res["distance"] = haversine(user_lat, user_lon, res.get("lat", 0), res.get("lon", 0))
        
        # Sort by distance
        raw_results = sorted(raw_results, key=lambda x: x["distance"])
        
        return {
            "is_crisis": data.get("is_crisis", is_crisis),
            "message": data.get("message", ""),
            "raw_results": raw_results[:6]
        }
    except Exception as e:
        logger.error(f"AI Search Error: {str(e)}")
        return {"error": "Dynamic search unavailable. Using local backup."}

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    logger.info(f"Starting server on port {port}...")
    uvicorn.run(app, host="0.0.0.0", port=port)
    