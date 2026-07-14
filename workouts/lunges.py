# workouts/lunges.py
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

def calculate_angle(a, b, c):
    """Calculate angle between three points"""
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - np.arctan2(a[1]-b[1], a[0]-b[0])
    angle = np.abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180 else angle

def extract_features(frame, pose):
    """Extract 18 features from a frame for Lunge model"""
    results = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if results.pose_landmarks:
        lm = results.pose_landmarks.landmark
        # 9 key landmarks used for training (18 features)
        ids = [0, 11, 12, 13, 14, 23, 24, 25, 26]
        features = []
        for i in ids:
            features.extend([lm[i].x, lm[i].y])
        return features, lm
    return None, None

def start_lunge_session(data_dir):
    """Run Lunge ML detection and return correct/incorrect reps"""
    csv_path = os.path.join(data_dir, "lunge", "lunge_dataset.csv")
    if not os.path.exists(csv_path):
        raise Exception(f"Lunge dataset not found at {csv_path}")

    # Load dataset
    df = pd.read_csv(csv_path)
    X = df.drop("label", axis=1)
    le = LabelEncoder()
    y = le.fit_transform(df["label"])

    # Train RandomForest
    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X, y)

    # Start MediaPipe pose detection
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(
        static_image_mode=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise Exception("Camera not found or cannot be opened!")

    correct = 0
    incorrect = 0
    state = "down"
    frames_up = 0
    frames_down = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        features, lm = extract_features(frame, pose)
        if features is not None:
            pred = model.predict([features])[0]
            label = le.inverse_transform([pred])[0]

            # Calculate shoulder angle using the landmarks in the 9-landmark set
            shoulder = calculate_angle(
                [lm[13].x, lm[13].y],  # left elbow
                [lm[11].x, lm[11].y],  # left shoulder
                [lm[23].x, lm[23].y]   # left hip
            )

            # Detect rep up/down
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
                    correct += 1
                else:
                    incorrect += 1

        # Display counters
        cv2.putText(frame, f"Correct: {correct}", (10,50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
        cv2.putText(frame, f"Incorrect: {incorrect}", (10,100), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255), 2)

        cv2.imshow("Lunge Trainer", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    pose.close()

    return correct, incorrect
