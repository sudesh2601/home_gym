# =========================================
# SQUAT SESSION (Camera + ML Detection)
# =========================================

import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, render_template, jsonify
from collections import deque

app = Flask(__name__)

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils


def calculate_angle(a, b, c):
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1]-b[1], c[0]-b[0]) - \
              np.arctan2(a[1]-b[1], a[0]-b[0])

    angle = np.abs(radians * 180.0 / np.pi)
    return 360-angle if angle > 180 else angle


def start_squat_session():

    cap = cv2.VideoCapture(0)

    correct_count = 0
    wrong_count = 0

    stage = None  # up / down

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

                hip = [lm[23].x, lm[23].y]
                knee = [lm[25].x, lm[25].y]
                ankle = [lm[27].x, lm[27].y]

                knee_angle = calculate_angle(hip, knee, ankle)

                # Down position
                if knee_angle < 90:
                    stage = "down"

                # Up position (completed squat)
                if knee_angle > 160 and stage == "down":

                    # Check if squat was deep enough
                    if knee_angle < 100:
                        correct_count += 1
                    else:
                        wrong_count += 1

                    stage = "up"

                # Display angle
                cv2.putText(frame,
                            f"Knee Angle: {int(knee_angle)}",
                            (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (255, 255, 255),
                            2)

            cv2.putText(frame,
                        f"Correct Squats: {correct_count}",
                        (20, 90),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 0),
                        2)

            cv2.putText(frame,
                        f"Wrong Squats: {wrong_count}",
                        (20, 130),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2)

            cv2.imshow("Squat Detector", frame)

            if cv2.waitKey(10) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

    return correct_count, wrong_count


