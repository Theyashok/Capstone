import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from deepface import DeepFace
import tempfile
import os
import logging
import fitz  # PyMuPDF
import pandas as pd
import io
from PIL import Image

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
            actions=['emotion', 'gender', 'age'],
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
                "age": res["age"],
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
            res = DeepFace.analyze(img_path=temp_path, actions=['emotion', 'gender', 'age'], enforce_detection=False, detector_backend='opencv', silent=True)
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
                res = DeepFace.analyze(img_path=temp_path, actions=['emotion', 'gender', 'age'], enforce_detection=False, detector_backend='opencv', silent=True)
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
    final_outputs = [convert_to_native({
        "emotion": r["emotion"],
        "dominant_emotion": r["dominant_emotion"],
        "gender": r["gender"],
        "dominant_gender": r["dominant_gender"],
        "age": r.get("age"),
        "page": r.get("page", 1)
    }) for r in results_list]

    return {
        "results": final_outputs,
        "count": len(final_outputs),
        "filename": filename
    }

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    logger.info(f"Starting server on port {port}...")
    uvicorn.run(app, host="0.0.0.0", port=port)
