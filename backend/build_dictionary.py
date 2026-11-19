"""
SignLearn - Sign Dictionary Builder
-------------------------------------
Builds / refreshes the data behind the Sign Dictionary page (/dictionary).

It reads the signs you have already trained and:
  1. adds every sign from labels_alphabet.txt, labels_number.txt,
     labels_word.txt and labels_dynamic.txt to dictionary.json
     (anything you already wrote there - descriptions, related signs -
     is KEPT, never overwritten);
  2. draws a "hand map" picture for each sign from your own recordings:
       - static signs  -> the average hand pose from landmarks_data_<cat>.csv
       - moving signs  -> the path of the wrist and index fingertip, from
                          dynamic_data/<label>/*.npy
     saved as static/signs/<slug>_ref.png

RUN (in the TRAINING venv - needs pandas + matplotlib), from the folder
that has your labels_*.txt, CSV files and dynamic_data/:
    python build_dictionary.py

Then copy dictionary.json and the static/ folder next to auth.py.

ADD YOUR OWN MEDIA (optional, the page picks these up automatically):
    static/signs/<slug>.mp4   (or .webm)   a short video of the sign
    static/signs/<slug>.jpg   (or .png .gif .webp)   a photo of the sign
  where <slug> is the label in lowercase with spaces as underscores:
  "A" -> a.mp4,   "Thank You" -> thank_you.jpg,   "7" -> 7.png

Then edit dictionary.json by hand to add "description" (how to make the
sign) and "related" (a list of similar / related labels).
"""

import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from dynamic_config import SEQ_LEN, FEATURES, MAX_HANDS, DATA_DIR

CATEGORIES = ["alphabet", "number", "word", "dynamic"]
OUT_JSON = "dictionary.json"
OUT_DIR = os.path.join("static", "signs")

EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20), (0, 17),
]
HAND_COLORS = ["#FF6FA5", "#8C7AE6"]
BG = "#F5F9FF"


def slugify(label):
    return re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")


def read_labels(category):
    path = f"labels_{category}.txt"
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]


def draw_pose(ax, pose, alpha=1.0):
    """pose: (hands, 21, 3). Draws every hand that has data."""
    for h in range(pose.shape[0]):
        pts = pose[h]
        if not np.any(pts):
            continue
        color = HAND_COLORS[h % 2]
        for a, b in EDGES:
            ax.plot([pts[a, 0], pts[b, 0]], [pts[a, 1], pts[b, 1]],
                    color=color, lw=2.4, alpha=alpha, solid_capstyle="round")
        ax.scatter(pts[:, 0], pts[:, 1], s=16, color=color, alpha=alpha, zorder=3)


def finish_axes(ax, pts_xy):
    pts_xy = pts_xy[np.any(pts_xy != 0, axis=1)]
    if len(pts_xy):
        lo, hi = pts_xy.min(0), pts_xy.max(0)
        span = max(hi - lo) or 0.1
        mid = (lo + hi) / 2
        pad = span * 0.12 + 0.01
        ax.set_xlim(mid[0] - span / 2 - pad, mid[0] + span / 2 + pad)
        ax.set_ylim(mid[1] + span / 2 + pad, mid[1] - span / 2 - pad)   # y grows downward
    ax.set_aspect("equal")
    ax.axis("off")


def save_fig(fig, slug):
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(os.path.join(OUT_DIR, f"{slug}_ref.png"), dpi=110, facecolor=BG)
    plt.close(fig)


def make_static_refs(category):
    csv_path = f"landmarks_data_{category}.csv"
    if not os.path.exists(csv_path):
        return 0
    import pandas as pd
    df = pd.read_csv(csv_path)
    count = 0
    for label, group in df.groupby("label"):
        values = group.drop(columns="label").mean().values.astype(float)
        pose = values.reshape(MAX_HANDS, 21, 3)
        fig, ax = plt.subplots(figsize=(2.6, 2.6))
        fig.patch.set_facecolor(BG)
        draw_pose(ax, pose)
        finish_axes(ax, pose[..., :2].reshape(-1, 2))
        save_fig(fig, slugify(str(label)))
        count += 1
    return count


def make_dynamic_refs():
    if not os.path.isdir(DATA_DIR):
        return 0
    count = 0
    for label in sorted(os.listdir(DATA_DIR)):
        folder = os.path.join(DATA_DIR, label)
        if not os.path.isdir(folder):
            continue
        clips = [np.load(os.path.join(folder, f)) for f in os.listdir(folder)
                 if f.endswith(".npy")]
        clips = [c for c in clips if c.shape == (SEQ_LEN, FEATURES)]
        if not clips:
            continue
        arr = np.stack(clips)
        present = arr != 0
        mean = arr.sum(0) / np.maximum(present.sum(0), 1)            # average, ignoring missing hands
        seq = mean.reshape(SEQ_LEN, MAX_HANDS, 21, 3)

        fig, ax = plt.subplots(figsize=(2.6, 2.6))
        fig.patch.set_facecolor(BG)
        all_xy = []
        last = seq[-1]
        draw_pose(ax, last, alpha=0.25)                              # faint hand at the END of the motion
        t = np.linspace(0, 1, SEQ_LEN)
        for h in range(MAX_HANDS):
            for joint in (0, 8):                                     # wrist and index fingertip
                xy = seq[:, h, joint, :2]
                keep = np.any(xy != 0, axis=1)
                if keep.sum() < 3:
                    continue
                xy, tt = xy[keep], t[keep]
                ax.plot(xy[:, 0], xy[:, 1], color="#C9DEF7", lw=1.5, zorder=1)
                ax.scatter(xy[:, 0], xy[:, 1], c=tt, cmap="cool", s=14, zorder=2)
                ax.scatter(*xy[0], s=60, facecolor="white", edgecolor="#4ECDC4", lw=2, zorder=4)
                ax.annotate("", xy=xy[-1], xytext=xy[-3],
                            arrowprops=dict(arrowstyle="-|>", color="#E8548A", lw=2), zorder=5)
                all_xy.append(xy)
        pts = np.concatenate(all_xy + [last[..., :2].reshape(-1, 2)]) if all_xy else last[..., :2].reshape(-1, 2)
        finish_axes(ax, pts)
        save_fig(fig, slugify(label))
        count += 1
    return count


def main():
    entries = {}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON, encoding="utf-8") as f:
            for e in json.load(f):
                entries[(e["category"], e["label"])] = e

    added = 0
    for category in CATEGORIES:
        for label in read_labels(category):
            key = (category, label)
            if key not in entries:
                entries[key] = {"label": label, "category": category,
                                "description": "", "related": []}
                added += 1

    order = {c: i for i, c in enumerate(CATEGORIES)}
    result = sorted(entries.values(), key=lambda e: (order.get(e["category"], 9), e["label"].lower()))
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"{OUT_JSON}: {len(result)} signs ({added} new)")

    n = 0
    for category in ("alphabet", "number", "word"):
        n += make_static_refs(category)
    n += make_dynamic_refs()
    print(f"{OUT_DIR}: {n} hand-map pictures drawn")

    print("\nNext: fill in 'description' and 'related' in dictionary.json, and drop optional")
    print("photos/videos into static/signs/ (see the top of this file).")
    print("Copy dictionary.json and the static/ folder next to auth.py.")


if __name__ == "__main__":
    main()
