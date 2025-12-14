import cv2
cap = cv2.VideoCapture("../4.mp4")
print("open:", cap.isOpened())
for i in range(5):
    ret, f = cap.read()
    print(i, "ret:", ret)
cap.release()
