import cv2
from deepface import DeepFace
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("NeuralVision-Demo")

def run_demo():
    print("--- NeuralVision AI Standalone Demo ---")
    print("Initializing camera and models...")
    
    # Try to find a working camera index
    cap = None
    for index in [0, 1, 2]:
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            print(f"Success: Camera found at index {index}")
            break
        cap.release()
    
    if not cap or not cap.isOpened():
        print("\n[!] Error: Could not open any webcam.")
        print("macOS Users: You must grant Camera permission to your Terminal or IDE.")
        print("Go to: System Settings > Privacy & Security > Camera")
        return

    print("Starting real-time demo. Press 'q' to quit.")

    # Frame skipping to maintain real-time performance on CPU
    frame_count = 0
    results = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Only analyze every 5th frame to avoid lag on CPU
        if frame_count % 5 == 0:
            try:
                # Use detector_backend='opencv' for speed or 'ssd' for accuracy
                results = DeepFace.analyze(
                    frame, 
                    actions=['emotion', 'gender'], 
                    enforce_detection=False,
                    detector_backend='opencv', 
                    silent=True
                )
            except Exception as e:
                logger.error(f"Analysis error: {e}")

        for res in results:
            # Check if a face was actually detected (region might be the whole image if enforce_detection=False)
            # But typically it return a region.
            region = res['region']
            x, y, w, h = region['x'], region['y'], region['w'], region['h']
            
            # Draw rectangle
            cv2.rectangle(frame, (x, y), (x+w, y+h), (99, 102, 241), 2)
            
            # Label
            emotion = res['dominant_emotion']
            gender = res['dominant_gender']
            label = f"{gender}, {emotion}"
            cv2.putText(frame, label, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        cv2.imshow('NeuralVision AI - Press Q to Quit', frame)
        frame_count += 1

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_demo()
