import cv2

print("OpenCV:", cv2.__version__)
print("FaceDetectorYN available:", hasattr(cv2, "FaceDetectorYN_create"))
print("DNN available:", hasattr(cv2, "dnn"))
