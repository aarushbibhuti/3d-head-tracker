import cv2

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    # flips horizontally
    frame = cv2.flip(frame, 1)

    #greys out
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # normalizes contrast to fix lighting
    gray = cv2.equalizeHist(gray)


    faces = face_cascade.detectMultiScale(gray, 1.15, 6, minSize=(60, 60))
    for (x, y, w, h) in faces:
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 3)



    if not ret:
        break

    cv2.imshow("Webcam", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()