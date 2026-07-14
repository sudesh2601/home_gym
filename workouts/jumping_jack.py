import cv2
import os
import mediapipe as mp
import numpy as np
import pandas as pd
import time
from collections import deque
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

try:
    import pyttsx3  # Optional; if unavailable or blocked, speech feedback is skipped.
except Exception:  # pragma: no cover
    pyttsx3 = None

_engine = None
_last_speak_time = 0.0


def _get_engine():
    global _engine
    if _engine is not None:
        return _engine
    if pyttsx3 is None:
        return None
    if os.environ.get("DISABLE_TTS") == "1":
        return None
    try:
        eng = pyttsx3.init()
        eng.setProperty("rate", 170)
        _engine = eng
        return _engine
    except Exception:
        # Some environments (e.g. locked-down Windows / server contexts) block SAPI5 access.
        return None

def speak(text):
    global _last_speak_time
    eng = _get_engine()
    if eng is None:
        return
    now = time.time()
    if now - _last_speak_time > 2:
        eng.say(text)
        eng.runAndWait()
        _last_speak_time = now

def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180 else angle


def start_jumping_jack_session(data_dir):

    csv_path = os.path.join(data_dir, "jumping_jack", "jump_dataset.csv")

    if not os.path.exists(csv_path):
        raise Exception("Jump dataset not found!")

    df = pd.read_csv(csv_path)

    X = df.drop("label", axis=1)
    le = LabelEncoder()
    y = le.fit_transform(df["label"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)

    mp_pose = mp.solutions.pose
    mp_draw = mp.solutions.drawing_utils
    pose = mp_pose.Pose()

    cap = cv2.VideoCapture(0)

    correct_reps = 0
    incorrect_reps = 0
    state = "down"
    frames_up = 0
    frames_down = 0
    buffer = deque(maxlen=5)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)

        if results.pose_landmarks:
            mp_draw.draw_landmarks(
                frame,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS
            )

            lm = results.pose_landmarks.landmark

            ls = [lm[11].x, lm[11].y]
            le_ = [lm[13].x, lm[13].y]
            lw = [lm[15].x, lm[15].y]
            la = [lm[27].x, lm[27].y]
            ra = [lm[28].x, lm[28].y]

            shoulder = calculate_angle(le_, ls, la)
            leg_dist = np.linalg.norm(np.array(la) - np.array(ra))

            features = [shoulder, 0, 0, 0, leg_dist, 0]

            pred = model.predict([features])[0]
            label = le.inverse_transform([pred])[0]

            if shoulder > 155:
                frames_up += 1
            else:
                frames_up = 0

            if shoulder < 85:
                frames_down += 1
            else:
                frames_down = 0

            if frames_up > 5 and state == "down":
                state = "up"

            if frames_down > 5 and state == "up":
                state = "down"
                if label == "correct":
                    correct_reps += 1
                    speak("Good rep")
                else:
                    incorrect_reps += 1
                    speak("Bad form")

        cv2.putText(frame, f"Correct: {correct_reps}", (10,50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.putText(frame, f"Incorrect: {incorrect_reps}", (10,100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        cv2.imshow("Jumping Jack Trainer", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    return correct_reps, incorrect_reps
