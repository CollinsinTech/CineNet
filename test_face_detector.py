import cv2

cascade_path = (
    cv2.data.haarcascades
    + "haarcascade_frontalface_default.xml"
)

detector = cv2.CascadeClassifier(cascade_path)

print("OpenCV:", cv2.__version__)
print("Face cascade loaded:", not detector.empty())
print("Cascade path:", cascade_path)
