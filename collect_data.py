import cv2
import csv
import os
import time
import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==========================================
# SETTINGS
# ==========================================

DATASET_DIR = "dataset"
MODEL_PATH = "hand_landmarker.task"

# Each alphabet ki 300 samples
SAMPLES_PER_SIGN = 300


# ==========================================
# CHECK MODEL FILE
# ==========================================

if not os.path.exists(MODEL_PATH):
    print("ERROR: hand_landmarker.task not found!")
    print("Please put hand_landmarker.task inside Sign_Language_Project folder.")
    exit()


# ==========================================
# MEDIAPIPE HAND LANDMARKER
# ==========================================

base_options = python.BaseOptions(
    model_asset_path=MODEL_PATH
)

options = vision.HandLandmarkerOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    num_hands=1
)

detector = vision.HandLandmarker.create_from_options(options)


# ==========================================
# CAMERA
# ==========================================

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("ERROR: Camera could not be opened.")
    detector.close()
    exit()


print("\n==========================================")
print("     SIGN LANGUAGE DATA COLLECTION")
print("==========================================")
print("A-Z : Select alphabet")
print("ESC : Exit")
print("==========================================\n")


# ==========================================
# MAIN LOOP
# ==========================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Could not read camera.")
        break

    # Mirror camera
    frame = cv2.flip(frame, 1)

    # Display instructions
    cv2.putText(
        frame,
        "Press A-Z to collect | ESC to exit",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    cv2.imshow(
        "Sign Language Data Collection",
        frame
    )

    key = cv2.waitKey(1) & 0xFF


    # ======================================
    # ESC = EXIT
    # ======================================

    if key == 27:
        break


    # ======================================
    # A-Z = SELECT ALPHABET
    # ======================================

    if ord("a") <= key <= ord("z"):

        label = chr(key).upper()

        print("\n------------------------------------------")
        print(f"Selected Alphabet: {label}")
        print("------------------------------------------")
        print("Show the hand sign clearly.")
        print("Starting collection in 3 seconds...")

        # Countdown
        for i in range(3, 0, -1):

            ret, countdown_frame = cap.read()

            if not ret:
                break

            countdown_frame = cv2.flip(
                countdown_frame,
                1
            )

            cv2.putText(
                countdown_frame,
                f"GET READY: {label}",
                (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 255, 255),
                2
            )

            cv2.putText(
                countdown_frame,
                str(i),
                (300, 250),
                cv2.FONT_HERSHEY_SIMPLEX,
                4,
                (0, 255, 255),
                5
            )

            cv2.imshow(
                "Sign Language Data Collection",
                countdown_frame
            )

            cv2.waitKey(1000)


        # ==================================
        # CREATE FOLDER
        # ==================================

        folder = os.path.join(
            DATASET_DIR,
            label
        )

        os.makedirs(
            folder,
            exist_ok=True
        )


        # ==================================
        # CSV FILE
        # ==================================

        csv_file = os.path.join(
            folder,
            "data.csv"
        )


        # ==================================
        # CHECK EXISTING DATA
        # ==================================

        file_exists = os.path.exists(
            csv_file
        )


        # ==================================
        # COLLECT SAMPLES
        # ==================================

        count = 0

        with open(
            csv_file,
            "a",
            newline=""
        ) as f:

            writer = csv.writer(f)

            while count < SAMPLES_PER_SIGN:

                ret, frame = cap.read()

                if not ret:
                    print("Camera frame error.")
                    break

                frame = cv2.flip(
                    frame,
                    1
                )


                # ==================================
                # CONVERT BGR TO RGB
                # ==================================

                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )


                # ==================================
                # MEDIAPIPE IMAGE
                # ==================================

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )


                # ==================================
                # TIMESTAMP
                # ==================================

                timestamp = int(
                    time.time() * 1000
                )


                # ==================================
                # DETECT HAND
                # ==================================

                result = detector.detect_for_video(
                    mp_image,
                    timestamp
                )


                # ==================================
                # HAND FOUND
                # ==================================

                if result.hand_landmarks:

                    landmarks = result.hand_landmarks[0]


                    # ==================================
                    # WRIST = LANDMARK 0
                    # ==================================

                    wrist_x = landmarks[0].x
                    wrist_y = landmarks[0].y
                    wrist_z = landmarks[0].z


                    features = []


                    # ==================================
                    # 21 LANDMARKS
                    # ==================================

                    for landmark in landmarks:

                        x = landmark.x - wrist_x
                        y = landmark.y - wrist_y
                        z = landmark.z - wrist_z

                        features.extend([
                            x,
                            y,
                            z
                        ])


                    # ==================================
                    # SAVE DATA
                    # ==================================

                    writer.writerow(
                        [label] + features
                    )

                    f.flush()

                    count += 1


                    # ==================================
                    # DISPLAY PROGRESS
                    # ==================================

                    cv2.putText(
                        frame,
                        f"Sign: {label}",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )

                    cv2.putText(
                        frame,
                        f"Samples: {count}/{SAMPLES_PER_SIGN}",
                        (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2
                    )


                    # ==================================
                    # HAND DETECTED MESSAGE
                    # ==================================

                    cv2.putText(
                        frame,
                        "HAND DETECTED",
                        (20, 120),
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
                        "Show your hand clearly",
                        (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2
                    )


                # ==================================
                # SHOW CAMERA
                # ==================================

                cv2.imshow(
                    "Sign Language Data Collection",
                    frame
                )


                # ==================================
                # ESC DURING COLLECTION = EXIT
                # ==================================

                if cv2.waitKey(1) & 0xFF == 27:

                    cap.release()
                    cv2.destroyAllWindows()
                    detector.close()

                    print("\nData collection stopped.")
                    exit()


        # ======================================
        # COLLECTION COMPLETE
        # ======================================

        print(
            f"\n{label} completed!"
        )

        print(
            f"Saved samples: {count}"
        )

        print(
            f"File: {csv_file}"
        )


# ==========================================
# CLOSE EVERYTHING
# ==========================================

cap.release()

cv2.destroyAllWindows()

detector.close()


print("\n==========================================")
print("DATA COLLECTION STOPPED")
print("==========================================")