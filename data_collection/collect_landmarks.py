"""
SignLearn - Hand Landmark Data Collection Script
--------------------------------------------------
Uses MediaPipe Hands to capture 21 hand landmarks from your webcam
and saves them to a CSV file, labeled by sign, for training your
TensorFlow Lite classifier later.

INSTALL (run once in your terminal):
    pip install mediapipe opencv-python pandas

HOW TO USE:
    1. Run the script:  python collect_landmarks.py
    2. Type the label of the sign you want to record (e.g. "A", "Hello")
       when prompted in the terminal.
    3. A camera window opens. Position your hand so MediaPipe can see it
       (landmarks will be drawn on your hand when detected).
    4. Press 's' to save the current frame's landmarks under that label.
    5. Press 'n' to stop this sign and type a new label for the next one.
    6. Press 'q' to quit and finish collecting.

OUTPUT:
    landmarks_data_<category>.csv - one file per category (alphabet /
    number / word), so each can be trained into its own separate
    model.tflite later via train_model.py.

TIP: Aim for 30-50 samples per sign, varying hand angle/position
slightly each time, for a more robust model.
"""

import cv2
import mediapipe as mp
import pandas as pd
import os

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

MAX_HANDS = 2

CATEGORIES = {
    "1": "alphabet",
    "2": "number",
    "3": "word",
}


def choose_category():
    print("\nWhich category are you recording signs for?")
    print("  1) Alphabet (A-Z)")
    print("  2) Numbers (0-9)")
    print("  3) Words (Hello, Thank You, etc.)")
    choice = input("Enter 1, 2, or 3: ").strip()
    return CATEGORIES.get(choice, "word")


def load_existing_data(csv_path):
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path).values.tolist()
    return []


def save_data(csv_path, rows):
    columns = ["label"]
    for h in range(MAX_HANDS):
        for i in range(21):
            columns += [f"h{h}_x{i}", f"h{h}_y{i}", f"h{h}_z{i}"]
    df = pd.DataFrame(rows, columns=columns)
    df.to_csv(csv_path, index=False)


def landmarks_to_row(label, multi_hand_landmarks):
    """Builds a fixed-length row for up to MAX_HANDS hands.
    Missing hands are padded with zeros so every row has the same length,
    regardless of whether 1 or 2 hands were visible."""
    row = [label]
    hands_data = list(multi_hand_landmarks) if multi_hand_landmarks else []

    for h in range(MAX_HANDS):
        if h < len(hands_data):
            for lm in hands_data[h].landmark:
                row += [lm.x, lm.y, lm.z]
        else:
            row += [0.0] * (21 * 3)  # pad missing hand with zeros
    return row


def main():
    category = choose_category()
    csv_path = f"landmarks_data_{category}.csv"
    print(f"\nRecording for category: {category.upper()}  ->  saving to {csv_path}")

    rows = load_existing_data(csv_path)
    print(f"Loaded {len(rows)} existing samples from {csv_path}" if rows else "Starting a new dataset.")

    label = input("\nEnter the label for the sign you want to record (e.g. A, Hello): ").strip()
    saved_count = sum(1 for r in rows if r[0] == label)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam. Check your camera connection/permissions.")
        return

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=MAX_HANDS,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    ) as hands:

        print("\nControls: 's' = save sample | 'n' = new label | 'q' = quit\n")

        last_hands_data = None

        while True:
            success, frame = cap.read()
            if not success:
                print("Failed to grab frame from camera.")
                break

            frame = cv2.flip(frame, 1)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb_frame)

            last_hands_data = None
            num_hands_detected = 0
            if results.multi_hand_landmarks:
                last_hands_data = results.multi_hand_landmarks
                num_hands_detected = len(results.multi_hand_landmarks)
                for hand_landmarks in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            status = f"[{category}] Label: {label} | Saved: {saved_count} | Hands detected: {num_hands_detected}"
            cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, "s=save  n=new label  q=quit", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)

            cv2.imshow("SignLearn - Data Collection", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('s'):
                if last_hands_data is not None:
                    rows.append(landmarks_to_row(label, last_hands_data))
                    saved_count += 1
                    save_data(csv_path, rows)
                    print(f"Saved sample #{saved_count} for '{label}' ({num_hands_detected} hand(s))")
                else:
                    print("No hand detected - move your hand into frame and try again.")

            elif key == ord('n'):
                label = input("\nEnter the new label: ").strip()
                saved_count = sum(1 for r in rows if r[0] == label)

            elif key == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nDone. Total samples in {csv_path}: {len(rows)}")


if __name__ == "__main__":
    main()
