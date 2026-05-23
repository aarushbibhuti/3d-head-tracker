import cv2

model_path = "models/yunet2023.onnx"
detector = cv2.FaceDetectorYN.create(model_path, "", (0, 0), score_threshold=0.6, nms_threshold=0.3)
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()

    # makes sure there is actually in input
    if not ret:
        break


    # dont need the underscore, throwaway
    h, w, _ = frame.shape
    detector.setInputSize((w, h))

    _, faces = detector.detect(frame)


    if faces is not None:
        for face in faces:
            fx, fy, fw, fh = map(int, face[:4])
            cv2.rectangle(frame, (fx, fy), (fx + fw, fy + fh), (255, 0, 0), 3)

            features = face[4:14].reshape(5, 2)

            for thing in features:
                thingx, thingy = int(thing[0]), int(thing[1])

                cv2.circle(frame, (thingx, thingy), 3, (0, 255, 0), -1)

    frame = cv2.flip(frame, 1)

    cv2.imshow("Webcam", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()