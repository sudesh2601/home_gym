# =========================================
# SIMPLE PLANK DETECTOR (Correct / Wrong Count)
# =========================================

from flask import Flask, render_template, jsonify
import cv2
import mediapipe as mp
import numpy as np
from collections import deque

app = Flask(__name__)

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils


# ---------------- ANGLE FUNCTION ----------------
def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - \
              np.arctan2(a[1]-b[1], a[0]-b[0])

    angle = np.abs(radians * 180.0 / np.pi)
    return 360 - angle if angle > 180 else angle


# ---------------- CAMERA SESSION ----------------
def start_plank_session():

    cap = cv2.VideoCapture(0)

    correct_count = 0
    wrong_count = 0
    state = None
    hold_frames = 0
    buffer = deque(maxlen=8)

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
                ankle = [lm[27].x, lm[27].y]

                back_angle = calculate_angle(shoulder, hip, ankle)

                buffer.append(back_angle)
                smooth_back = np.mean(buffer)

                # Valid plank posture range
                if smooth_back > 150:
                    hold_frames += 1

                    if 160 < smooth_back < 185:
                        status = "Correct"
                        color = (0, 255, 0)

                        if hold_frames > 20 and state != "correct":
                            correct_count += 1
                            state = "correct"
                    else:
                        status = "Wrong"
                        color = (0, 0, 255)

                        if hold_frames > 20 and state != "wrong":
                            wrong_count += 1
                            state = "wrong"
                else:
                    hold_frames = 0
                    state = None
                    status = "Not in Plank"
                    color = (255, 255, 255)

                cv2.putText(frame, f"Form: {status}",
                            (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1, color, 2)

            cv2.putText(frame, f"Correct Count: {correct_count}",
                        (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)

            cv2.putText(frame, f"Wrong Count: {wrong_count}",
                        (20, 130),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 0, 255), 2)

            cv2.imshow("Plank Detector", frame)

            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

    return correct_count, wrong_count


