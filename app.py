import os
import sys
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from flask import Flask, render_template, request, redirect, url_for, jsonify, session
from flask_mail import Mail, Message
import mysql.connector
from werkzeug.security import generate_password_hash, check_password_hash

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from workouts.burpees import start_burpees_session
from workouts.jumping_jack import start_jumping_jack_session
from workouts.lunges import start_lunge_session
from workouts.plank import start_plank_session
from workouts.pushup import start_pushup_session
from workouts.squats import start_squat_session
from workouts.mountain_climber import start_session
# =====================================
# BASE DIRECTORY
# =====================================
base_dir = os.path.dirname(os.path.abspath(__file__))
if sys.prefix == getattr(sys, "base_prefix", sys.prefix):
    print("WARNING: Running outside the venv. Use .\\venv\\Scripts\\python app.py to avoid dependency conflicts.")

app = Flask(
    __name__,
    template_folder=os.path.join(base_dir, "frontend", "templates"),
    static_folder=os.path.join(base_dir, "frontend", "static")
)
app.secret_key = "supersecretkey"

# =====================================
# DATA DIRECTORY
# =====================================
data_dir = os.path.join(base_dir, "data")

# =====================================
# MYSQL CONNECTION
# =====================================
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="VSjs@2436",
    database="user_auth"
)
cursor = db.cursor()

# =====================================
# MAIL CONFIG
# =====================================
app.config.update(
    MAIL_SERVER='smtp.gmail.com',
    MAIL_PORT=587,
    MAIL_USE_TLS=True,
    MAIL_USERNAME='sudeshv2601@gmail.com',
    MAIL_PASSWORD='kjypxtemrxkmuscx'
)
mail = Mail(app)
otp_storage = {}

# =====================================
# LOAD ML WORKOUT MODEL
# =====================================
# Note: this code runs at import time because the `/guide` route needs the model.
# Keep it resilient so the Flask server can still start if the dataset/permissions are missing.
label_encoders = {}
scaler = None
model = None

try:
    dataset_path = os.path.join(data_dir, "model", "workout_dataset.csv")
    data = pd.read_csv(dataset_path)

    categorical_cols = ["Gender", "BodyType", "Stress"]
    for col in categorical_cols:
        le = LabelEncoder()
        data[col] = le.fit_transform(data[col])
        label_encoders[col] = le

    X = data[["Age", "Gender", "Height_cm", "Weight_kg", "Calorie_intake_kcal", "BodyType", "Sleep_hours", "Stress"]]
    y = data[
        [
            "Pushups_min",
            "Pushups_reps",
            "Plank_min",
            "Plank_reps",
            "Burpees_min",
            "Burpees_reps",
            "MountainClimber_min",
            "MountainClimber_reps",
            "Squats_min",
            "Squats_reps",
            "JumpingJack_min",
            "JumpingJack_reps",
            "Lungs_min",
            "Lungs_reps",
        ]
    ]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # `n_jobs=-1` can trigger permission errors in some locked-down Windows environments.
    model = RandomForestRegressor(n_estimators=500, max_depth=12, random_state=42, n_jobs=1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    print(f"ML model trained! MAE: {mae:.2f}")
except Exception as e:
    print("ML model init failed:", e)

# =====================================
# ROUTES
# =====================================
@app.route('/send_otp', methods=['POST'])
def send_otp():
    email = request.form.get('email')
    if not email:
        return jsonify(success=False, message="Email is required")
    
    otp = np.random.randint(100000, 999999)
    otp_storage[email] = otp

    try:
        msg = Message("Your OTP Code", sender=app.config['MAIL_USERNAME'], recipients=[email])
        msg.body = f"Your OTP is: {otp}"
        mail.send(msg)
        return jsonify(success=True)
    except Exception as e:
        print("MAIL ERROR:", e)
        return jsonify(success=False, error=str(e))
    


@app.route('/')
def index():
    return redirect(url_for('login'))

# --------- LOGIN & SIGNUP ----------
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form.get('email')
        password = request.form.get('password')
        cursor.execute("SELECT password FROM users WHERE email=%s", (email,))
        user = cursor.fetchone()
        if user and check_password_hash(user[0], password):
            session['user'] = email
            return redirect(url_for('page1'))
        return render_template('login.html', error="Invalid Credentials")
    return render_template('login.html')

@app.route('/signup')
def signup():
    return render_template('signup.html')
@app.route('/verify_otp', methods=['POST'])
def verify_otp():
    email = request.form.get('email')  # <- request.form, NOT request.json
    otp = request.form.get('otp')

    # Debugging prints
    print(f"Email received: {email}")
    print(f"OTP received: {otp}")
    print(f"Stored OTP: {otp_storage.get(email)}")

    if email in otp_storage and str(otp_storage[email]) == str(otp):
        otp_storage.pop(email)  # Remove OTP after successful verification
        return jsonify({"success": True})
    return jsonify({"success": False, "message": "Invalid OTP"})

@app.route('/create_account', methods=['POST'])
def create_account():
    username = request.form.get('username')
    email = request.form.get('email')
    password = request.form.get('password')
    hashed_password = generate_password_hash(password)
    cursor.execute(
        "INSERT INTO users (username, email, password) VALUES (%s,%s,%s)",
        (username, email, hashed_password)
    )
    db.commit()
    return jsonify({"success": True})

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('login'))

@app.route('/page1')
def page1():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('page1.html')

# --------- CAMERA WORKOUTS ----------
@app.route('/start_burpees')
def start_burpees():
    if 'user' not in session:
        return redirect(url_for('login'))
    correct, incorrect = start_burpees_session(data_dir)
    return jsonify({"correct_reps": correct, "incorrect_reps": incorrect})

@app.route('/start_jumping_jack')
def start_jumping_jack():
    if 'user' not in session:
        return redirect(url_for('login'))
    correct, incorrect = start_jumping_jack_session(data_dir)
    return render_template("jumping_jack.html", correct_reps=correct, incorrect_reps=incorrect)

@app.route('/lunges')
def lunges():
    if 'user' not in session:
        session['user'] = 'test_user'
    return render_template('lunges.html')

@app.route('/start_lunges')
def start_lunges():
    if 'user' not in session:
        return redirect(url_for('lunges'))
    try:
        correct, incorrect = start_lunge_session(data_dir)
        return jsonify({"correct_reps": correct, "incorrect_reps": incorrect})
    except Exception as e:
        return jsonify({"error": str(e)})

# --------- ML WORKOUT GUIDE ----------
@app.route('/guide', methods=['GET', 'POST'])
def guide():
    if model is None or scaler is None or not label_encoders:
        return render_template('guide.html', error="Workout model is not available on this server.", submitted=False), 503
    if request.method == 'POST':
        try:
            age = int(request.form['age'])
            gender = request.form['gender'].capitalize()
            height = float(request.form['height'])
            weight = float(request.form['weight'])
            calories = float(request.form['calories'])
            body_type = request.form['body_type'].capitalize()
            sleep = float(request.form['sleep'])
            stress = request.form['stress'].capitalize()

            gender_encoded = label_encoders['Gender'].transform([gender])[0]
            body_type_encoded = label_encoders['BodyType'].transform([body_type])[0]
            stress_encoded = label_encoders['Stress'].transform([stress])[0]

            user_features = np.array([[age, gender_encoded, height, weight, calories, body_type_encoded, sleep, stress_encoded]])
            user_features_scaled = scaler.transform(user_features)

            workout_pred = model.predict(user_features_scaled)[0]

            exercises = ['Pushups', 'Plank', 'Burpees', 'Mountain Climber', 'Squats', 'Jumping Jack', 'Lungs']
            results = []
            for i, ex in enumerate(exercises):
                minutes = round(workout_pred[i*2], 1)
                reps = int(round(workout_pred[i*2 + 1]))
                results.append({"exercise": ex, "minutes": minutes, "reps": reps})

            return render_template('guide.html', results=results, submitted=True)
        except Exception as e:
            return render_template('guide.html', error=str(e), submitted=False)

    return render_template('guide.html', submitted=False)

# =====================================
# ---------- PLANK PAGE ----------

    # ---------------- ROUTES ----------------
# Plank page route
@app.route('/plank')
def plank():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('plank.html')

# Plank session start route
@app.route('/start_plank')
def start_plank():
    if 'user' not in session:
        return redirect(url_for('login'))

    # Call your existing function that tracks plank reps
    correct, wrong = start_plank_session()

    # Return counts as JSON for front-end use
    return jsonify({
        "correct_count": correct,
        "wrong_count": wrong
    })

# ---------- pushup PAGE ----------

@app.route('/pushup')
def pushup():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('pushup.html')


@app.route('/start_pushup')
def start_pushup():
    if 'user' not in session:
        return redirect(url_for('login'))

    correct, wrong = start_pushup_session()

    return jsonify({
        "correct_count": correct,
        "wrong_count": wrong
    })

@app.route('/squat')
def squat():
    if 'user' not in session:
        return redirect(url_for('login'))
    return render_template('squat.html')


@app.route('/start_squat')
def start_squat():
    if 'user' not in session:
        return redirect(url_for('login'))

    correct, incorrect = start_squat_session()

    return jsonify({
        "correct_count": correct,
        "incorrect_count": incorrect
    })
# --------------------------
@app.route('/')
def home():
    return render_template("mountain_climber.html")


@app.route('/start')
def start():
    correct, incorrect = start_session()
    return jsonify({
        "correct": correct,
        "incorrect": incorrect
    })





if __name__ == "__main__":
    # host='0.0.0.0' allows external connections.
    # Turn debug=False if sharing with the public to prevent remote code execution vulnerabilities!
    app.run(host='0.0.0.0', port=5000, debug=False)


