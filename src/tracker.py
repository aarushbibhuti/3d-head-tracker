import cv2
import numpy as np

class HeadTracker:
    def __init__(self, model_path="models/yunet2023.onnx"):
        self.detector = cv2.FaceDetectorYN.create(model_path, "", (0, 0), score_threshold=0.6, nms_threshold=0.3)

        self.model_points = np.array([
            (0.0, 0.0, 0.0),    # Nose tip
            (-3.0, 4.5, -4.5),  # Left eye
            (3.0, 4.5, -4.5),   # Right eye
            (-2.5, -3.5, -3.5), # Left mouth corner
            (2.5, -3.5, -3.5)   # Right mouth corner
        ], dtype=np.float32)


        self.camera_matrix = None
        self.dist_coeffs = np.zeros((4, 1))

    def get_head_position(self, frame):
        h, w, _ = frame.shape
        self.detector.setInputSize((w, h))

        #only runs once
        if self.camera_matrix is None:
            focal_length = w
            center = (w/2, h/2)
            self.camera_matrix = np.array([
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1]
            ], dtype=np.float32)

        _, faces = self.detector.detect(frame)

        if faces is not None:
            face = faces[0]

            image_points = np.array([
                (face[8], face[9]),    # Nose tip
                (face[6], face[7]),    # Left Eye
                (face[4], face[5]),    # Right Eye
                (face[12], face[13]),  # Left Mouth
                (face[10], face[11])   # Right Mouth
            ], dtype=np.float32)

            success, rvec, tvec = cv2.solvePnP(self.model_points, image_points, self.camera_matrix, self.dist_coeffs, flags=cv2.SOLVEPNP_EPNP)

            if success:
                x = tvec[0][0]
                y = tvec[1][0]
                z = tvec[2][0]
                return x, y, z
        return None