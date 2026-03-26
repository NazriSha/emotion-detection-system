import cv2
import numpy as np
import os
from tensorflow.keras.models import load_model

class EmotionDetector:
    def __init__(self, model_path='model/emotion_model.h5'):
        self.emotions = ['Anger', 'Disgust', 'Fear', 'Happiness', 'Neutral', 'Sadness', 'Surprise']
        self.model = None
        self.face_cascade = None
        
        # Load trained Keras CNN model
        try:
            if os.path.exists(model_path):
                self.model = load_model(model_path)
        except Exception as e:
            self.model = None

        # Load face detection model
        haar_cascade_path = os.path.join(cv2.data.haarcascades, 'haarcascade_frontalface_default.xml')
        if os.path.exists(haar_cascade_path):
            self.face_cascade = cv2.CascadeClassifier(haar_cascade_path)
            if self.face_cascade.empty():
                self.face_cascade = None

    def detect_emotions(self, frame):
        # Convert to grayscale for face detection
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Detect faces
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        
        result = {
            'faces': [],
            'emotions': {}
        }
        
        for (x, y, w, h) in faces:
            # Extract face ROI
            face_roi = gray[y:y+h, x:x+w]
            
            # Resize to 48x48 (model input size)
            resized_face = cv2.resize(face_roi, (48, 48))
            
            # Normalize
            normalized_face = resized_face / 255.0
            
            # Store face coordinates
            face_coords = {'x': int(x), 'y': int(y), 'width': int(w), 'height': int(h)}
            result['faces'].append(face_coords)
            
            # Initialize scores dictionary
            emotion_scores = {emotion: 0 for emotion in self.emotions}
            dominant_emotion = "N/A"

            if self.model is not None and self.face_cascade is not None:
                try:
                    # Prepare input for CNN
                    cnn_input = normalized_face.reshape(1, 48, 48, 1)
                    emotion_probs = self.model.predict(cnn_input, verbose=0)[0]

                    # Update scores and get dominant emotion
                    for i, emotion in enumerate(self.emotions):
                        emotion_scores[emotion] = int(emotion_probs[i] * 100)
                    dominant_emotion = self.emotions[np.argmax(emotion_probs)]
                except Exception:
                    emotion_scores = {emotion: -1 for emotion in self.emotions}
                    dominant_emotion = "Error"

            dominant_score = emotion_scores[dominant_emotion]
            
            # Determine color based on emotion valence
            # Green for positive, red for negative, yellow for neutral
            if dominant_emotion in ['Happy', 'Surprise']:
                color = (0, 255, 0)  # Green (BGR)
            elif dominant_emotion in ['Angry', 'Disgust', 'Fear', 'Sad']:
                color = (0, 0, 255)  # Red (BGR)
            else:  # Neutral
                color = (0, 255, 255)  # Yellow (BGR)
            
            # Add wireframe with appropriate color
            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            
            # Store emotion scores
            result['emotions'] = emotion_scores
        
        return frame, result
