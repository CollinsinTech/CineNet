import mediapipe as mp

vision = mp.tasks.vision

print("MediaPipe:", mp.__version__)
print("PoseLandmarker available:", hasattr(vision, "PoseLandmarker"))
print("PoseLandmarkerOptions available:", hasattr(vision, "PoseLandmarkerOptions"))
print("RunningMode available:", hasattr(mp.tasks, "vision"))
