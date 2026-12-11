import cv2
import sys
import os

print("Executable:", sys.executable)
print("OpenCV:", cv2.__version__)
print("OpenCV location:", cv2.__file__)

video = r"C:\Users\USER\Desktop\AcousticGuard\1119.mp4"

print("Testing:", video)

cap = cv2.VideoCapture(video)

print("Opened:", cap.isOpened())

if cap.isOpened():
    print("Backend:", cap.getBackendName())
    ret, frame = cap.read()
    print("Frame decoded:", ret)

    if ret:
        print("Resolution:", frame.shape)

    cap.release()

input("Press Enter to close...")
