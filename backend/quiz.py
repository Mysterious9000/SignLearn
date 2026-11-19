"""
SignLearn - Quiz Game Backend
-----------------------------------
A game-mode version of the live recognizer: shows the player a target
sign, gives them a few seconds to perform it in front of the camera,
and scores them based on whether the model recognizes the correct sign
in time.

Loads a SEPARATE model per category (alphabet / number / word), each
trained independently by train_model.py. Whichever mode the player
picks determines which model does the live prediction for that game.
Categories with no trained model yet are simply unavailable in the
mode picker.

Expected files (only categories you've trained need to be present):
    model_alphabet.tflite   labels_alphabet.txt
    model_number.tflite     labels_number.txt
    model_word.tflite       labels_word.txt
    model_dynamic.tflite    labels_dynamic.txt   (moving signs, train_dynamic.py;
                                                  needs dynamic_config.py alongside)

SETUP:
Uses the same venv as app.py (venv_backend). If you haven't already:
    venv_backend\\Scripts\\activate
    pip install flask mediapipe==0.10.14 opencv-python numpy ai-edge-litert
    pip install protobuf==4.25.3

RUN:
    python quiz.py

Then open your browser to:
    http://127.0.0.1:5001
"""

from flask import Flask, render_template, Response, jsonify, session, redirect, request
import cv2
import mediapipe as mp
import numpy as np
import threading
import random
import time
import os
from collections import deque
from config import SECRET_KEY
from dynamic_config import SEQ_LEN, SAMPLE_HZ
import auth  # reuses auth.py's save_score() / get_user_by_id() - see bottom of file

try:
    from tflite_runtime.interpreter import Interpreter
except ImportError:
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        raise ImportError(
            "No TFLite interpreter found. Run: pip install ai-edge-litert "
            "(or pip install tflite-runtime if supported on your platform)"
        )

CONFIDENCE_THRESHOLD = 0.6
MAX_HANDS = 2          # must match collect_landmarks.py / train_model.py
SAMPLE_INTERVAL = 1.0 / SAMPLE_HZ   # dynamic mode: seconds between window snapshots
ROUND_SECONDS = 8       # time given per round
TOTAL_ROUNDS = 10       # rounds per game

app = Flask(__name__)
app.secret_key = SECRET_KEY  # shared with auth.py - see config.py

LOGIN_URL = "http://127.0.0.1:5002/login"  # auth.py's login page

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils


# ---------------------------------------------------------------
# Load one model per category. A category is only available if both
# its .tflite and .txt files exist - missing ones are skipped, and
# the mode picker in quiz.html will grey them out via /categories.
# ---------------------------------------------------------------

CATEGORY_FILES = {
    "alphabet": ("model_alphabet.tflite", "labels_alphabet.txt"),
    "number": ("model_number.tflite", "labels_number.txt"),
    "word": ("model_word.tflite", "labels_word.txt"),
    "dynamic": ("model_dynamic.tflite", "labels_dynamic.txt"),   # moving signs, see train_dynamic.py
}

loaded_models = {}  # category -> {"interpreter", "input_details", "output_details", "labels"}

for category, (model_file, labels_file) in CATEGORY_FILES.items():
    if not (os.path.exists(model_file) and os.path.exists(labels_file)):
        print(f"[quiz.py] Skipping '{category}' - {model_file} or {labels_file} not found.")
        continue

    with open(labels_file, "r") as f:
        labels = [line.strip() for line in f if line.strip()]

    interpreter = Interpreter(model_path=model_file)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    input_shape = input_details[0]["shape"]          # (1, 126) static, (1, 30, 126) dynamic
    loaded_models[category] = {
        "interpreter": interpreter,
        "input_details": input_details,
        "output_details": interpreter.get_output_details(),
        "labels": labels,
        "is_sequence": len(input_shape) == 3,
        "seq_len": int(input_shape[1]) if len(input_shape) == 3 else 1,
    }
    print(f"[quiz.py] Loaded '{category}' model with {len(labels)} signs: {labels}")

if not loaded_models:
    raise RuntimeError(
        "No trained models found. Run train_model.py for at least one "
        "category (alphabet / number / word) before starting quiz.py."
    )

state_lock = threading.Lock()

# Rolling window of recent hand snapshots, used only by the dynamic model.
frame_buffer = deque(maxlen=SEQ_LEN)

# Live prediction (updated every frame, same as app.py)
current_prediction = {"label": None, "confidence": 0.0}

# Game state
game_state = {
    "active": False,
    "target": None,
    "category": None,        # must be one of loaded_models' keys once a game starts
    "round_number": 0,
    "score": 0,
    "streak": 0,
    "round_start_time": None,
    "round_result": None,   # "correct" | "timeout" | None (still playing)
    "game_over": False,
}


def predict_landmarks(category, landmarks):
    """landmarks: a flat 126-value list (static models) or a list of
    SEQ_LEN such lists (dynamic model). Adds the batch dimension."""
    model = loaded_models[category]
    input_data = np.array([landmarks], dtype=np.float32)
    model["interpreter"].set_tensor(model["input_details"][0]["index"], input_data)
    model["interpreter"].invoke()
    output = model["interpreter"].get_tensor(model["output_details"][0]["index"])[0]
    best_idx = int(np.argmax(output))
    confidence = float(output[best_idx])
    return model["labels"][best_idx], confidence


def pick_new_target(exclude=None):
    pool = loaded_models[game_state["category"]]["labels"]
    choices = [c for c in pool if c != exclude] or pool
    return random.choice(choices)


def start_new_round():
    with state_lock:
        game_state["target"] = pick_new_target(exclude=game_state["target"])
        game_state["round_start_time"] = time.time()
        game_state["round_result"] = None
        frame_buffer.clear()   # so the previous round's movement can't count for this one


def generate_frames():
    global current_prediction

    cap = cv2.VideoCapture(0)
    last_sample_time = 0.0
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=MAX_HANDS,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    ) as hands:

        while True:
            success, frame = cap.read()
            if not success:
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            hands_data = results.multi_hand_landmarks if results.multi_hand_landmarks else []
            label, confidence = None, 0.0
            active_category = game_state["category"]  # snapshot, may be None if no game started yet

            for hand_landmarks in hands_data:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            landmarks_flat = []
            for h in range(MAX_HANDS):
                if h < len(hands_data):
                    for lm in hands_data[h].landmark:
                        landmarks_flat += [lm.x, lm.y, lm.z]
                else:
                    landmarks_flat += [0.0] * (21 * 3)

            if active_category and active_category in loaded_models:
                if loaded_models[active_category]["is_sequence"]:
                    # DYNAMIC: keep a rolling window of the last SEQ_LEN snapshots
                    # (sampled by time, same as collect_dynamic.py) and classify the window.
                    now = time.time()
                    if now - last_sample_time >= SAMPLE_INTERVAL:
                        last_sample_time = now
                        with state_lock:
                            frame_buffer.append(landmarks_flat)
                    with state_lock:
                        window = list(frame_buffer)
                    seq_len = loaded_models[active_category]["seq_len"]
                    if len(window) >= seq_len and any(any(v != 0.0 for v in s) for s in window):
                        label, confidence = predict_landmarks(active_category, window[-seq_len:])
                elif hands_data:
                    # STATIC: single-frame prediction as before
                    label, confidence = predict_landmarks(active_category, landmarks_flat)

            with state_lock:
                current_prediction = {"label": label, "confidence": round(confidence, 3)}

                # --- Game scoring logic ---
                if game_state["active"] and game_state["round_result"] is None:
                    elapsed = time.time() - game_state["round_start_time"]

                    if (label == game_state["target"] and confidence >= CONFIDENCE_THRESHOLD):
                        game_state["round_result"] = "correct"
                        game_state["score"] += 1
                        game_state["streak"] += 1
                    elif elapsed >= ROUND_SECONDS:
                        game_state["round_result"] = "timeout"
                        game_state["streak"] = 0

            overlay = f"Target: {game_state['target']}" if game_state["active"] else "Quiz not started"
            cv2.putText(frame, overlay, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)
            if label:
                cv2.putText(frame, f"Seeing: {label} ({confidence*100:.0f}%)", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

            ok, buffer = cv2.imencode(".jpg", frame)
            if not ok:
                continue

            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n")

    cap.release()


@app.route("/")
def index():
    if "user_id" not in session:
        return redirect(LOGIN_URL)
    return render_template("quiz.html", username=session.get("username"))


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                     mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/categories")
def categories():
    """Tells the frontend which quiz modes have a trained model
    available, and how many signs each one knows."""
    return jsonify({
        category: len(loaded_models[category]["labels"]) if category in loaded_models else 0
        for category in CATEGORY_FILES
    })


@app.route("/start_game")
def start_game():
    category = request.args.get("category", "")

    if category not in loaded_models:
        # Fall back to whichever category actually has a model loaded
        category = next(iter(loaded_models))

    with state_lock:
        game_state.update({
            "active": True,
            "category": category,
            "round_number": 1,
            "score": 0,
            "streak": 0,
            "game_over": False,
            "target": None,
            "round_result": None,
        })
    start_new_round()
    return jsonify(get_status())


@app.route("/next_round")
def next_round():
    with state_lock:
        if game_state["round_number"] >= TOTAL_ROUNDS:
            game_state["active"] = False
            game_state["game_over"] = True

            # Save the finished game's score under the logged-in user
            user_id = session.get("user_id")
            if user_id:
                auth.save_score(user_id, game_state["score"], TOTAL_ROUNDS)

            return jsonify(get_status())
        game_state["round_number"] += 1
    start_new_round()
    return jsonify(get_status())


@app.route("/status")
def status():
    return jsonify(get_status())


def get_status():
    with state_lock:
        elapsed = (time.time() - game_state["round_start_time"]) if game_state["round_start_time"] else 0
        time_left = max(0, ROUND_SECONDS - elapsed) if game_state["active"] else 0
        return {
            "active": game_state["active"],
            "target": game_state["target"],
            "category": game_state["category"],
            "round_number": game_state["round_number"],
            "total_rounds": TOTAL_ROUNDS,
            "score": game_state["score"],
            "streak": game_state["streak"],
            "round_result": game_state["round_result"],
            "time_left": round(time_left, 1),
            "game_over": game_state["game_over"],
            "current_prediction": current_prediction,
        }


if __name__ == "__main__":
    app.run(debug=False, threaded=True, port=5001)
