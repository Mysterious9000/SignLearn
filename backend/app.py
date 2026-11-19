"""
SignLearn - Flask Backend (Live Prediction)
-----------------------------------------------
Runs a Flask web server that:
  1. Opens your webcam.
  2. Uses MediaPipe to detect hand landmarks in real time.
  3. Feeds those landmarks into your trained model.tflite.
  4. Streams the live video (with predictions overlaid) to a webpage,
     and exposes the current prediction as a JSON API endpoint.

IMPORTANT - ENVIRONMENT NOTE:
This script uses `tflite-runtime` instead of full TensorFlow. This is
intentional: full TensorFlow and MediaPipe fight over protobuf versions
in the same environment (you hit this during training). tflite-runtime
is a lightweight package that ONLY runs .tflite models - it doesn't
need TensorFlow at all, so it installs cleanly alongside MediaPipe.
.\.venv\Scripts\activate.bat
SETUP (use a NEW venv, separate from your training venv):
    py -3.11 -m venv venv_backend
    venv_backend\\Scripts\\activate
    pip install flask mediapipe==0.10.14 opencv-python numpy
    pip install tflite-runtime
    pip install protobuf==4.25.3

    (If tflite-runtime fails to install on your platform, use:
     pip install ai-edge-litert
     and change the import line below accordingly - see comment.)

FOLDER SETUP:
Copy these two files from model_training/ into backend/:
    - model.tflite
    - labels.txt

RUN:
    python app.py

Then open your browser to:
    http://127.0.0.1:5000
"""

from flask import Flask, render_template, Response, jsonify
import cv2
import mediapipe as mp
import numpy as np
import threading

# Lightweight TFLite inference (no TensorFlow needed).
# Tries tflite-runtime first, falls back to ai-edge-litert (Google's
# newer replacement package - used automatically if tflite-runtime
# has no wheel available for your Python version/platform).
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

MODEL_PATH = "model.tflite"
LABELS_PATH = "labels.txt"
CONFIDENCE_THRESHOLD = 0.6
MAX_HANDS = 2  # must match what was used in collect_landmarks.py / train_model.py

app = Flask(__name__)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

# Load labels
with open(LABELS_PATH, "r") as f:
    class_names = [line.strip() for line in f if line.strip()]

# Load TFLite model
interpreter = Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Shared state between the video loop and the API endpoint
state_lock = threading.Lock()
current_prediction = {"label": None, "confidence": 0.0}


def predict_landmarks(landmarks_flat):
    """Run the TFLite model on a single flattened landmark array (63 values)."""
    input_data = np.array([landmarks_flat], dtype=np.float32)
    interpreter.set_tensor(input_details[0]["index"], input_data)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]["index"])[0]

    best_idx = int(np.argmax(output))
    confidence = float(output[best_idx])
    label = class_names[best_idx]
    return label, confidence


def generate_frames():
    global current_prediction

    cap = cv2.VideoCapture(0)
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

            label_text = "No hand detected"
            hands_data = results.multi_hand_landmarks if results.multi_hand_landmarks else []

            if hands_data:
                for hand_landmarks in hands_data:
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                # Build the same fixed-length, zero-padded vector used in training
                landmarks_flat = []
                for h in range(MAX_HANDS):
                    if h < len(hands_data):
                        for lm in hands_data[h].landmark:
                            landmarks_flat += [lm.x, lm.y, lm.z]
                    else:
                        landmarks_flat += [0.0] * (21 * 3)

                label, confidence = predict_landmarks(landmarks_flat)

                with state_lock:
                    current_prediction = {"label": label, "confidence": round(confidence, 3)}

                if confidence >= CONFIDENCE_THRESHOLD:
                    label_text = f"{label} ({confidence * 100:.0f}%)"
                else:
                    label_text = f"Unsure ({label}, {confidence * 100:.0f}%)"
            else:
                with state_lock:
                    current_prediction = {"label": None, "confidence": 0.0}

            cv2.putText(frame, label_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)

            ok, buffer = cv2.imencode(".jpg", frame)
            if not ok:
                continue
            frame_bytes = buffer.tobytes()

            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")

    cap.release()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/video_feed")
def video_feed():
    return Response(generate_frames(),
                     mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/prediction")
def prediction():
    with state_lock:
        return jsonify(current_prediction)


if __name__ == "__main__":
    app.run(debug=False, threaded=True)