# =========================================
# MOUNTAIN CLIMBER - FLASK VERSION
# =========================================

import cv2
import mediapipe as mp
import numpy as np
import time
from flask import Flask, render_template, jsonify

app = Flask(__name__)

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils


# --------------------------
# Angle Function
# --------------------------
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - \
              np.arctan2(a[1]-b[1], a[0]-b[0])

    angle = np.abs(radians * 180.0 / np.pi)

    if angle > 180:
        angle = 360 - angle

    return angle


# --------------------------
# Mountain Climber Session
# --------------------------
def start_session():

    cap = cv2.VideoCapture(0)

    correct_reps = 0
    incorrect_reps = 0
    stage = None
    min_knee_angle = 180
    last_rep_time = 0
    rep_cooldown = 1.0

    with mp_pose.Pose(min_detection_confidence=0.7,
                      min_tracking_confidence=0.7) as pose:

        while cap.isOpened():

            ret, frame = cap.read()
            if not ret:
                break

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(image)

            if results.pose_landmarks:

                mp_draw.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS
                )

                lm = results.pose_landmarks.landmark

                shoulder = [lm[11].x, lm[11].y]
                hip = [lm[23].x, lm[23].y]
                knee = [lm[25].x, lm[25].y]
                ankle = [lm[27].x, lm[27].y]

                body_angle = calculate_angle(shoulder, hip, ankle)
                knee_angle = calculate_angle(hip, knee, ankle)

                # Check plank position
                if 165 <= body_angle <= 180:

                    min_knee_angle = min(min_knee_angle, knee_angle)

                    if knee_angle < 95:
                        stage = "down"

                    if knee_angle > 150 and stage == "down":

                        current_time = time.time()

                        if current_time - last_rep_time > rep_cooldown:

                            # Check depth
                            if min_knee_angle < 85:
                                correct_reps += 1
                            else:
                                incorrect_reps += 1

                            last_rep_time = current_time

                        stage = "up"
                        min_knee_angle = 180

            # Display counts
            cv2.putText(frame, f"Correct: {correct_reps}",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 255, 0), 2)

            cv2.putText(frame, f"Incorrect: {incorrect_reps}",
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX,
                        1, (0, 0, 255), 2)

            cv2.imshow("Mountain Climber Detector", frame)

            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

    return correct_reps, incorrect_reps


# --------------------------
# Routes
