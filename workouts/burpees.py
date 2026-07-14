import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from collections import deque

# ===============================
# MAIN FUNCTION CALLED FROM FLASK
# ===============================
def start_burpees_session(data_dir):

    VIDEO_PATH = os.path.join(data_dir, "burpees", "video")
    IMAGE_CORRECT_PATH = os.path.join(data_dir, "burpees", "images", "correct")
    IMAGE_INCORRECT_PATH = os.path.join(data_dir, "burpees", "images", "incorrect")
    CSV_PATH = os.path.join(data_dir, "burpees", "burpees_dataset.csv")

    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=False)
    mp_drawing = mp.solutions.drawing_utils

    correct_reps = 0
    incorrect_reps = 0
    stage = None
    rep_in_progress = False
    started = False
    window = deque(maxlen=5)

    # ===============================
    # HELPER FUNCTIONS
    # ===============================
    def calculate_angle(a, b, c):
        a, b, c = np.array(a), np.array(b), np.array(c)
        radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
        angle = np.abs(radians*180.0/np.pi)
        return angle if angle <= 180 else 360 - angle

    def extract_features(frame):
        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb)
        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            shoulder = [lm[11].x*w, lm[11].y*h]
            hip = [lm[23].x*w, lm[23].y*h]
            knee = [lm[25].x*w, lm[25].y*h]
            ankle = [lm[27].x*w, lm[27].y*h]
            elbow = [lm[13].x*w, lm[13].y*h]
            wrist = [lm[15].x*w, lm[15].y*h]

            knee_angle = calculate_angle(hip, knee, ankle)
            plank_angle = calculate_angle(shoulder, hip, ankle)
            elbow_angle = calculate_angle(shoulder, elbow, wrist)

            return [knee_angle, plank_angle, elbow_angle], results.pose_landmarks

        return [0, 0, 0], None

    # ===============================
    # LOAD IMAGE DATASET
    # ===============================
    X_img, y_img = [], []

    for folder_path, label in [(IMAGE_CORRECT_PATH,"correct"), (IMAGE_INCORRECT_PATH,"incorrect")]:
        if not os.path.exists(folder_path):
            continue
        for img_file in os.listdir(folder_path):
            img_path = os.path.join(folder_path,img_file)
            frame = cv2.imread(img_path)
            if frame is not None:
                X_img.append(extract_features(frame)[0])
                y_img.append(label)

    if len(X_img) == 0:
        raise Exception("Dataset not found!")

    X = np.array(X_img)
    y = np.array(y_img)

    le = LabelEncoder()
    y_enc = le.fit_transform(y)

    model = RandomForestClassifier(n_estimators=200)
    model.fit(X, y_enc)

    # ===============================
    # START CAMERA
    # ===============================
    cap = cv2.VideoCapture(0)

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        features, landmarks = extract_features(frame)
        knee, plank, elbow = features

        if knee != 0:
            pred = model.predict([features])[0]
            label = le.inverse_transform([pred])[0]

            if knee < 100:
                stage = "down"
            if knee > 160 and stage == "down":
                if label == "correct":
                    correct_reps += 1
                else:
                    incorrect_reps += 1
                stage = "up"

        if landmarks:
            mp_drawing.draw_landmarks(frame, landmarks, mp_pose.POSE_CONNECTIONS)

        cv2.putText(frame,f"Correct: {correct_reps}",(20,40),
                    cv2.FONT_HERSHEY_SIMPLEX,1,(0,255,0),2)
        cv2.putText(frame,f"Incorrect: {incorrect_reps}",(20,80),
                    cv2.FONT_HERSHEY_SIMPLEX,1,(0,0,255),2)

        cv2.imshow("Burpees Analyzer",frame)

        if cv2.waitKey(10)&0xFF==ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

    return correct_reps, incorrect_reps
