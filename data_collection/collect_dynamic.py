"""
SignLearn - Dynamic Sign Recorder
-----------------------------------
Records short VIDEO-LIKE clips of hand landmarks for signs that involve
movement (e.g. J, Z, Hello, Thank You). Each clip is 30 snapshots over
1.5 seconds and is saved as one .npy file:

    dynamic_data/<label>/<timestamp>.npy      shape (30, 126)

RUN (in venv_collect, the same one as collect_landmarks.py):
    python collect_dynamic.py

CONTROLS (click the camera window first):
    r = record one clip (2 second "get ready", then 1.5 s recording)
    n = switch to a new label (type it in the terminal)
    d = delete the last clip you saved for this label
    q = quit

TIPS:
    - Do the WHOLE movement inside the 1.5 s "REC" window, start to end.
    - Record 30-40 clips per sign. Vary speed, position and distance a bit.
    - Keep your hands in frame the whole time. Clips where a hand is
      visible in fewer than 60% of snapshots are rejected automatically.
"""

import os
import time

import cv2
import mediapipe as mp
import numpy as np

from dynamic_config import SEQ_LEN, SAMPLE_HZ, MAX_HANDS, FEATURES, DATA_DIR

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

GET_READY_SECONDS = 2.0
MIN_HAND_FRACTION = 0.6      # clip rejected if hands seen in fewer snapshots than this


def frame_to_vector(multi_hand_landmarks):
    """Same 126-value layout as collect_landmarks.py (zero-padded)."""
    hands_data = list(multi_hand_landmarks) if multi_hand_landmarks else []
    vec = []
    for h in range(MAX_HANDS):
        if h < len(hands_data):
            for lm in hands_data[h].landmark:
                vec += [lm.x, lm.y, lm.z]
        else:
            vec += [0.0] * (21 * 3)
    return vec


def count_clips(label):
    folder = os.path.join(DATA_DIR, label)
    if not os.path.isdir(folder):
        return 0
    return len([f for f in os.listdir(folder) if f.endswith(".npy")])


def save_clip(label, clip):
    folder = os.path.join(DATA_DIR, label)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{int(time.time() * 1000)}.npy")
    np.save(path, np.array(clip, dtype=np.float32))
    return path


def delete_last_clip(label):
    folder = os.path.join(DATA_DIR, label)
    if not os.path.isdir(folder):
        return False
    files = sorted(f for f in os.listdir(folder) if f.endswith(".npy"))
    if not files:
        return False
    os.remove(os.path.join(folder, files[-1]))
    return True


def main():
    label = input("Enter the label for the dynamic sign (e.g. J, Hello): ").strip()
    if not label:
        print("Label cannot be empty.")
        return

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Could not open webcam.")
        return

    interval = 1.0 / SAMPLE_HZ
    state = "idle"            # idle -> countdown -> recording -> idle
    state_start = 0.0
    next_sample = 0.0
    clip, hands_seen = [], 0
    message = ""

    print("\nControls: r = record | n = new label | d = delete last | q = quit\n")

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=MAX_HANDS,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    ) as hands:

        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to grab frame.")
                break

            frame = cv2.flip(frame, 1)
            results = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            hands_found = bool(results.multi_hand_landmarks)
            if hands_found:
                for hl in results.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

            now = time.time()

            if state == "countdown":
                remaining = GET_READY_SECONDS - (now - state_start)
                if remaining <= 0:
                    state, next_sample, clip, hands_seen = "recording", now, [], 0
                else:
                    cv2.putText(frame, f"Get ready... {remaining:.1f}", (10, 90),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)

            elif state == "recording":
                if now >= next_sample:
                    clip.append(frame_to_vector(results.multi_hand_landmarks))
                    hands_seen += 1 if hands_found else 0
                    next_sample += interval
                cv2.circle(frame, (20, 100), 9, (0, 0, 255), -1)
                cv2.putText(frame, f"REC {len(clip)}/{SEQ_LEN}", (40, 108),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

                if len(clip) >= SEQ_LEN:
                    frac = hands_seen / SEQ_LEN
                    if frac >= MIN_HAND_FRACTION:
                        save_clip(label, clip)
                        message = f"Saved clip #{count_clips(label)} for '{label}'"
                    else:
                        message = f"Rejected - hand seen in only {frac*100:.0f}% of the clip"
                    print(message)
                    state = "idle"

            cv2.putText(frame, f"Label: {label} | Clips: {count_clips(label)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            cv2.putText(frame, "r=record  n=new label  d=delete last  q=quit", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            if message and state == "idle":
                cv2.putText(frame, message, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

            cv2.imshow("SignLearn - Dynamic Sign Recorder", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('r') and state == "idle":
                state, state_start, message = "countdown", now, ""
            elif key == ord('n') and state == "idle":
                label = input("\nEnter the new label: ").strip() or label
            elif key == ord('d') and state == "idle":
                message = "Deleted last clip" if delete_last_clip(label) else "Nothing to delete"
                print(message)
            elif key == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("\nDone. Clips per label:")
    if os.path.isdir(DATA_DIR):
        for lab in sorted(os.listdir(DATA_DIR)):
            print(f"  {lab}: {count_clips(lab)}")


if __name__ == "__main__":
    main()
