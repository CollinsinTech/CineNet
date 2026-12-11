import mediapipe as mp

print("MediaPipe version:", mp.__version__)
print("Solutions available:", hasattr(mp, "solutions"))
print("Tasks available:", hasattr(mp, "tasks"))
print("Face detection solution:", hasattr(getattr(mp, "solutions", None), "face_detection"))
