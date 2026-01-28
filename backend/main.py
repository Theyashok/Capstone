import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from deepface import DeepFace
import tempfile
import os
import logging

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

@app.get("/")
async def root():
    return {"message": "Emotion Detection API is running", "status": "healthy"}


@app.post("/analyze")
async def analyze_image(file: UploadFile = File(...)):
    # Save uploaded file to a temporary location
    contents = await file.read()
    if not contents:
        return {"error": "Empty file received"}

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as temp:
        temp.write(contents)
        temp_path = temp.name

    try:
        logger.info(f"Analyzing frame: {len(contents)} bytes")
        # Perform analysis using DeepFace
        # detector_backend='opencv' is requested by user for speed
        results = DeepFace.analyze(
            img_path=temp_path, 
            actions=['emotion', 'gender'],
            enforce_detection=False,
            detector_backend='opencv',
            silent=True
        )
        
        outputs = []
        if isinstance(results, dict):
            results = [results]
            
        for res in results:
            # Clean up the response to avoid numpy serialization errors
            outputs.append(convert_to_native({
                "emotion": res["emotion"],
                "dominant_emotion": res["dominant_emotion"],
                "gender": res["gender"],
                "dominant_gender": res["dominant_gender"],
                "region": res["region"]
            }))
        
        logger.info(f"Detected {len(outputs)} face(s)")
        return {"results": outputs, "count": len(outputs)}
    except Exception as e:
        logger.error(f"Analysis error: {str(e)}")
        return {"error": str(e)}
    finally:
        # Cleanup
        if os.path.exists(temp_path):
            os.remove(temp_path)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    logger.info(f"Starting server on port {port}...")
    uvicorn.run(app, host="0.0.0.0", port=port)
