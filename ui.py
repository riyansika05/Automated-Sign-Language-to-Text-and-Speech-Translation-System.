import tkinter as tk
from tkinter import messagebox
import cv2
import numpy as np
import pickle
import mediapipe as mp
import pyttsx3
import os
import time
import threading
from PIL import Image, ImageTk


BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR, "model", "sign_model.pkl"
)

TASK_PATH = os.path.join(
    BASE_DIR, "hand_landmarker.task"
)


if not os.path.exists(MODEL_PATH):
    messagebox.showerror(
        "Error",
        "sign_model.pkl not found."
    )
    raise SystemExit


if not os.path.exists(TASK_PATH):
    messagebox.showerror(
        "Error",
        "hand_landmarker.task not found."
    )
    raise SystemExit


# ============================================================
# LOAD MODEL
# ============================================================

with open(MODEL_PATH, "rb") as file:
    model_data = pickle.load(file)

X_train = model_data["X"]
y_train = model_data["y"]
mean = model_data["mean"]
std = model_data["std"]
k = model_data["k"]


# ============================================================
# MEDIAPIPE
# ============================================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


options = HandLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=TASK_PATH
    ),
    running_mode=VisionRunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

landmarker = HandLandmarker.create_from_options(options)


# ============================================================
# CAMERA
# ============================================================

cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not cap.isOpened():
    cap.release()
    cap = cv2.VideoCapture(0)

if not cap.isOpened():
    messagebox.showerror(
        "Camera Error",
        "Camera could not be opened."
    )
    raise SystemExit


cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


# ============================================================
# GLOBAL VARIABLES
# ============================================================

running = True

latest_frame = None

frame_lock = threading.Lock()

sentence = ""

current_letter = "-"

current_confidence = 0

last_added_letter = ""

last_add_time = 0

AUTO_ADD_DELAY = 1.5


# ============================================================
# PREDICTION
# ============================================================

def predict_letter(features):

    features = np.array(
        features,
        dtype=np.float32
    )

    features = (
        features - mean
    ) / (std + 1e-8)

    distances = np.linalg.norm(
        X_train - features,
        axis=1
    )

    nearest = np.argsort(
        distances
    )[:k]

    labels = y_train[nearest]

    values, counts = np.unique(
        labels,
        return_counts=True
    )

    prediction = values[
        np.argmax(counts)
    ]

    confidence = (
        np.max(counts) / k
    ) * 100

    return str(prediction), confidence


# ============================================================
# DRAW HAND
# ============================================================

def draw_hand(frame, landmarks):

    height, width, _ = frame.shape

    connections = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),

        (0, 5),
        (5, 6),
        (6, 7),
        (7, 8),

        (0, 9),
        (9, 10),
        (10, 11),
        (11, 12),

        (0, 13),
        (13, 14),
        (14, 15),
        (15, 16),

        (0, 17),
        (17, 18),
        (18, 19),
        (19, 20)
    ]

    points = []

    for landmark in landmarks:

        x = int(
            landmark.x * width
        )

        y = int(
            landmark.y * height
        )

        points.append(
            (x, y)
        )

        cv2.circle(
            frame,
            (x, y),
            5,
            (0, 255, 0),
            -1
        )

    for start, end in connections:

        cv2.line(
            frame,
            points[start],
            points[end],
            (255, 0, 0),
            2
        )


# ============================================================
# CAMERA THREAD
# ============================================================

def camera_thread():

    global running
    global latest_frame
    global current_letter
    global current_confidence
    global sentence
    global last_added_letter
    global last_add_time

    while running:

        ret, frame = cap.read()

        if not ret:
            time.sleep(0.05)
            continue

        frame = cv2.flip(
            frame,
            1
        )

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        try:

            result = landmarker.detect(
                mp_image
            )

        except Exception:
            result = None


        if result is not None:

            if len(
                result.hand_landmarks
            ) > 0:

                landmarks = (
                    result.hand_landmarks[0]
                )

                draw_hand(
                    frame,
                    landmarks
                )

                wrist_x = landmarks[0].x
                wrist_y = landmarks[0].y
                wrist_z = landmarks[0].z

                features = []

                for landmark in landmarks:

                    features.append(
                        landmark.x - wrist_x
                    )

                    features.append(
                        landmark.y - wrist_y
                    )

                    features.append(
                        landmark.z - wrist_z
                    )

                try:

                    prediction, confidence = (
                        predict_letter(features)
                    )

                    current_letter = prediction

                    current_confidence = confidence

                except Exception:

                    current_letter = "-"

                    current_confidence = 0


                cv2.putText(
                    frame,
                    "Sign: "
                    + current_letter,
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    "Confidence: "
                    + str(
                        round(
                            current_confidence,
                            1
                        )
                    )
                    + "%",
                    (20, 80),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )


                now = time.time()

                if (
                    current_confidence >= 80
                    and
                    current_letter != "-"
                    and
                    current_letter != last_added_letter
                    and
                    now - last_add_time
                    >= AUTO_ADD_DELAY
                ):

                    sentence += current_letter

                    last_added_letter = (
                        current_letter
                    )

                    last_add_time = now


            else:

                current_letter = "-"

                current_confidence = 0


        cv2.putText(
            frame,
            "Press X to close",
            (20, 450),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )


        with frame_lock:

            latest_frame = frame.copy()


# ============================================================
# UPDATE GUI
# ============================================================

def update_gui():

    if not running:
        return

    global latest_frame

    with frame_lock:

        if latest_frame is not None:

            frame = latest_frame.copy()

        else:

            frame = None


    if frame is not None:

        frame_rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        image = Image.fromarray(
            frame_rgb
        )

        image = image.resize(
            (640, 480)
        )

        photo = ImageTk.PhotoImage(
            image=image
        )

        camera_label.config(
            image=photo,
            text=""
        )

        camera_label.image = photo


    character_label.config(
        text="Character : "
        + current_letter
    )

    confidence_label.config(
        text="Confidence : "
        + str(
            round(
                current_confidence,
                1
            )
        )
        + "%"
    )

    sentence_label.config(
        text="Sentence : "
        + sentence
    )


    root.after(
        30,
        update_gui
    )


# ============================================================
# BUTTON FUNCTIONS
# ============================================================

def add_letter():

    global sentence
    global last_added_letter
    global last_add_time

    if current_letter != "-":

        sentence += current_letter

        last_added_letter = current_letter

        last_add_time = time.time()


def add_space():

    global sentence

    sentence += " "


def backspace():

    global sentence

    if len(sentence) > 0:

        sentence = sentence[:-1]


def clear_sentence():

    global sentence

    sentence = ""

    global last_added_letter

    last_added_letter = ""


# ============================================================
# SPEAK
# ============================================================

def speak_text():

    text = sentence.strip()

    if text == "":

        messagebox.showinfo(
            "Speak",
            "Please add some text first."
        )

        return

    try:

        speaker = pyttsx3.init()

        speaker.setProperty(
            "rate",
            140
        )

        speaker.setProperty(
            "volume",
            1.0
        )

        speaker.say(text)

        speaker.runAndWait()

        speaker.stop()

    except Exception as error:

        messagebox.showerror(
            "Speech Error",
            str(error)
        )


# ============================================================
# CLOSE
# ============================================================

def close_application():

    global running

    running = False

    time.sleep(0.1)

    try:
        cap.release()
    except:
        pass

    try:
        landmarker.close()
    except:
        pass

    root.destroy()


# ============================================================
# GUI
# ============================================================

root = tk.Tk()

root.title(
    "SIGN LANGUAGE TO TEXT AND SPEECH"
)

root.geometry(
    "1100x750"
)

root.configure(
    bg="white"
)


title_label = tk.Label(
    root,
    text="SIGN LANGUAGE TO TEXT AND SPEECH",
    font=("Arial", 24, "bold"),
    bg="white"
)

title_label.pack(
    pady=15
)


main_frame = tk.Frame(
    root,
    bg="white"
)

main_frame.pack(
    padx=20,
    pady=10
)


camera_frame = tk.Frame(
    main_frame,
    bg="black",
    width=640,
    height=480
)

camera_frame.grid(
    row=0,
    column=0,
    padx=15
)


camera_label = tk.Label(
    camera_frame,
    bg="black",
    fg="white",
    text="Starting Camera...",
    font=("Arial", 18)
)

camera_label.pack()


info_frame = tk.Frame(
    main_frame,
    bg="white"
)

info_frame.grid(
    row=0,
    column=1,
    padx=20,
    sticky="n"
)


character_label = tk.Label(
    info_frame,
    text="Character : -",
    font=("Arial", 20, "bold"),
    bg="white"
)

character_label.pack(
    pady=15
)


confidence_label = tk.Label(
    info_frame,
    text="Confidence : 0%",
    font=("Arial", 14),
    bg="white"
)

confidence_label.pack(
    pady=5
)


sentence_label = tk.Label(
    info_frame,
    text="Sentence : ",
    font=("Arial", 16, "bold"),
    bg="white",
    wraplength=330
)

sentence_label.pack(
    pady=20
)


suggestions_label = tk.Label(
    info_frame,
    text="Suggestions : HELLO | HELP | THANK YOU | PLEASE | GOOD | MORNING | YES | NO | WELCOME",
    font=("Arial", 12),
    bg="white",
    wraplength=330,
    justify="left"
)

suggestions_label.pack(
    pady=10
)


button_frame = tk.Frame(
    root,
    bg="white"
)

button_frame.pack(
    pady=15
)


tk.Button(
    button_frame,
    text="ADD LETTER",
    width=15,
    height=2,
    command=add_letter
).grid(
    row=0,
    column=0,
    padx=5
)


tk.Button(
    button_frame,
    text="SPACE",
    width=15,
    height=2,
    command=add_space
).grid(
    row=0,
    column=1,
    padx=5
)


tk.Button(
    button_frame,
    text="BACKSPACE",
    width=15,
    height=2,
    command=backspace
).grid(
    row=0,
    column=2,
    padx=5
)


tk.Button(
    button_frame,
    text="CLEAR",
    width=15,
    height=2,
    command=clear_sentence
).grid(
    row=0,
    column=3,
    padx=5
)


tk.Button(
    button_frame,
    text="SPEAK",
    width=15,
    height=2,
    command=speak_text
).grid(
    row=0,
    column=4,
    padx=5
)


# ============================================================
# START CAMERA THREAD
# ============================================================

thread = threading.Thread(
    target=camera_thread,
    daemon=True
)

thread.start()


root.protocol(
    "WM_DELETE_WINDOW",
    close_application
)

root.after(
    100,
    update_gui
)

root.mainloop()