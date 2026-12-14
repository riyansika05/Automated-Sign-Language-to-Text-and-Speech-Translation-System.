import cv2
import pickle
import numpy as np
import time
import os
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# FILE PATHS
# ==========================================

MODEL_PATH = "model/sign_model.pkl"
HAND_MODEL_PATH = "hand_landmarker.task"


# ==========================================
# CHECK FILES
# ==========================================

if not os.path.exists(MODEL_PATH):
    print("ERROR: sign_model.pkl not found!")
    print("Please run train_model.py first.")
    exit()

if not os.path.exists(HAND_MODEL_PATH):
    print("ERROR: hand_landmarker.task not found!")
    exit()


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

with open(MODEL_PATH, "rb") as file:
    model_data = pickle.load(file)


X_train = model_data["X"]
y_train = model_data["y"]
mean = model_data["mean"]
std = model_data["std"]
K = model_data["k"]


print("Model loaded successfully!")
print("Classes:", model_data["classes"])


# ==========================================
# CREATE MEDIAPIPE HAND LANDMARKER
# ==========================================

base_options = python.BaseOptions(
    model_asset_path=HAND_MODEL_PATH
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(
    options
)


# ==========================================
# CAMERA
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera could not be opened.")
    detector.close()
    exit()


print("\n==========================================")
print("       LIVE SIGN LANGUAGE DETECTION")
print("==========================================")
print("Show A-Z hand signs.")
print("Press ESC to exit.")
print("==========================================\n")


# ==========================================
# VARIABLES
# ==========================================

last_prediction = ""
confidence_text = ""
timestamp = 0


# ==========================================
# MAIN LOOP
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("Camera frame error.")
        break

    # Mirror camera
    frame = cv2.flip(frame, 1)

    # RGB conversion
    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    # MediaPipe image
    mp_image = mp.Image(
        image_format=mp.ImageFormat.SRGB,
        data=rgb_frame
    )

    # Increasing timestamp
    timestamp += 33

    # Detect hand
    result = detector.detect_for_video(
        mp_image,
        timestamp
    )


    # ======================================
    # IF HAND DETECTED
    # ======================================

    if result.hand_landmarks:

        landmarks = result.hand_landmarks[0]


        # ----------------------------------
        # DRAW LANDMARKS
        # ----------------------------------

        h, w, _ = frame.shape

        for landmark in landmarks:

            x = int(landmark.x * w)
            y = int(landmark.y * h)

            cv2.circle(
                frame,
                (x, y),
                5,
                (0, 255, 0),
                -1
            )


        # ----------------------------------
        # DRAW CONNECTIONS
        # ----------------------------------

        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),
            (0, 5), (5, 6), (6, 7), (7, 8),
            (0, 9), (9, 10), (10, 11), (11, 12),
            (0, 13), (13, 14), (14, 15), (15, 16),
            (0, 17), (17, 18), (18, 19), (19, 20),
            (5, 9), (9, 13), (13, 17)
        ]

        for start, end in connections:

            x1 = int(landmarks[start].x * w)
            y1 = int(landmarks[start].y * h)

            x2 = int(landmarks[end].x * w)
            y2 = int(landmarks[end].y * h)

            cv2.line(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )


        # ----------------------------------
        # WRIST
        # ----------------------------------

        wrist_x = landmarks[0].x
        wrist_y = landmarks[0].y
        wrist_z = landmarks[0].z


        # ----------------------------------
        # CREATE 63 FEATURES
        # ----------------------------------

        features = []

        for landmark in landmarks:

            x = landmark.x - wrist_x
            y = landmark.y - wrist_y
            z = landmark.z - wrist_z

            features.extend([
                x,
                y,
                z
            ])


        # ----------------------------------
        # NUMPY ARRAY
        # ----------------------------------

        features = np.array(
            features,
            dtype=np.float32
        )


        # ----------------------------------
        # NORMALIZE USING TRAINING VALUES
        # ----------------------------------

        features = (
            features - mean
        ) / std


        # ----------------------------------
        # CALCULATE DISTANCES
        # ----------------------------------

        distances = np.linalg.norm(
            X_train - features,
            axis=1
        )


        # ----------------------------------
        # GET NEAREST K SAMPLES
        # ----------------------------------

        nearest_indices = np.argsort(
            distances
        )[:K]


        nearest_labels = y_train[
            nearest_indices
        ]


        nearest_distances = distances[
            nearest_indices
        ]


        # ----------------------------------
        # MAJORITY VOTE
        # ----------------------------------

        labels, counts = np.unique(
            nearest_labels,
            return_counts=True
        )

        prediction_index = np.argmax(
            counts
        )

        prediction = labels[
            prediction_index
        ]


        # ----------------------------------
        # SIMPLE CONFIDENCE
        # ----------------------------------

        vote_count = counts[
            prediction_index
        ]

        confidence = (
            vote_count / K
        ) * 100


        last_prediction = prediction

        confidence_text = (
            f"{confidence:.0f}%"
        )


        # ----------------------------------
        # DISPLAY PREDICTION
        # ----------------------------------

        cv2.putText(
            frame,
            f"Sign: {prediction}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3
        )

        cv2.putText(
            frame,
            f"Confidence: {confidence:.0f}%",
            (20, 95),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.putText(
            frame,
            "HAND DETECTED",
            (20, 135),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )


    else:

        # ==================================
        # NO HAND
        # ==================================

        cv2.putText(
            frame,
            "Show your hand",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            2
        )

        cv2.putText(
            frame,
            "No hand detected",
            (20, 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )


    # ======================================
    # DISPLAY WINDOW
    # ======================================

    cv2.imshow(
        "Sign Language Detection",
        frame
    )


    # ======================================
    # ESC = EXIT
    # ======================================

    if cv2.waitKey(1) & 0xFF == 27:
        break


# ==========================================
# CLOSE
# ==========================================

cap.release()

cv2.destroyAllWindows()

detector.close()

print("\nLive detection stopped.")