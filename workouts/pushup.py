# ============================================
# PUSHUP BACKEND MODULE
# ============================================

from flask import Flask, render_template, jsonify, session, redirect, url_for
import cv2
import mediapipe as mp
import numpy as np
from collections import deque

app = Flask(__name__)
app.secret_key = "secret_key"

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils


# ---------------- Angle Calculation ----------------
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - \
              np.arctan2(a[1]-b[1], a[0]-b[0])

    angle = np.abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180 else angle


# ---------------- Pushup Detection ----------------
def start_pushup_session():

    cap = cv2.VideoCapture(0)

    correct_count = 0
    wrong_count = 0

    stage = None
    buffer = deque(maxlen=5)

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
                elbow = [lm[13].x, lm[13].y]
                wrist = [lm[15].x, lm[15].y]

                elbow_angle = calculate_angle(shoulder, elbow, wrist)
                buffer.append(elbow_angle)
                smooth_angle = np.mean(buffer)

                # DOWN position
                if smooth_angle < 90:
                    stage = "down"

                # UP position
                if smooth_angle > 160 and stage == "down":

                    # Check if form is good
                    if 160 < smooth_angle < 190:
                        correct_count += 1
                        status = "Correct"
                        color = (0,255,0)
                    else:
                        wrong_count += 1
                        status = "Wrong"
                        color = (0,0,255)

                    stage = "up"

                    cv2.putText(frame,
                                f"Rep: {status}",
                                (20,40),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1,color,2)

            cv2.putText(frame,f"Correct: {correct_count}",
                        (20,80),cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,(0,255,0),2)

            cv2.putText(frame,f"Wrong: {wrong_count}",
                        (20,120),cv2.FONT_HERSHEY_SIMPLEX,
                        0.9,(0,0,255),2)

            cv2.imshow("MSC Pushup Detector", frame)

            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

    return correct_count, wrong_count



