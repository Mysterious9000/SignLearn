"""
SignLearn - Auth + Leaderboard Backend (merged)
-----------------------------------------------------
Combines what were previously three separate files - database.py,
auth.py, and leaderboard.py - into a single Flask app. Handles:
    - Database setup (users + scores tables)
    - Registration / login / logout (Flask sessions, hashed passwords)
    - Leaderboard display (best score per user)

app.py (live recognizer) and quiz.py (quiz game) remain separate
scripts, unaffected by this merge.

SETUP:
    pip install flask

RUN:
    python auth.py

Then open your browser to:
    http://127.0.0.1:5002

Routes:
    /               -> redirects to /login or /dashboard
    /register       -> sign up page
    /login          -> log in page
    /logout         -> clears session
    /dashboard      -> landing page after login
    /leaderboard    -> leaderboard page
    /api/leaderboard -> JSON data used by the leaderboard page

Class mode (teachers create classes, students join with a code):
    /classes                         -> your classes (teacher or student view)
    /classes/create   (POST)         -> teacher creates a class
    /classes/join     (POST)         -> student joins with a 6-character code
    /classes/<id>                    -> class page + student progress table
    /classes/<id>/remove/<user_id>   (POST) -> teacher removes a student
    /classes/<id>/leave              (POST) -> student leaves
    /classes/<id>/delete             (POST) -> teacher deletes the class

Sign dictionary (built from dictionary.json by build_dictionary.py):
    /dictionary                      -> searchable list of every sign, with
                                        video / photo / hand-map and notes
"""

import sqlite3
import os
import re
import json
import secrets
from flask import Flask, render_template, request, redirect, url_for, session, flash, jsonify
from werkzeug.security import generate_password_hash, check_password_hash
from config import SECRET_KEY

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "signlearn.db")

app = Flask(__name__)
app.secret_key = SECRET_KEY  # shared with quiz.py - see config.py


# ---------------------------------------------------------------
# Database helpers (formerly database.py)
# ---------------------------------------------------------------

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            is_vip INTEGER DEFAULT 0,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # Handles upgrading a database created before is_vip/emoji existed.
    try:
        cur.execute("ALTER TABLE users ADD COLUMN is_vip INTEGER DEFAULT 0")
    except sqlite3.OperationalError:
        pass  # column already exists

    try:
        cur.execute("ALTER TABLE users ADD COLUMN emoji TEXT DEFAULT '🙂'")
    except sqlite3.OperationalError:
        pass  # column already exists

    # Class mode: every account is either a 'student' or a 'teacher'.
    # Existing accounts become students automatically.
    try:
        cur.execute("ALTER TABLE users ADD COLUMN role TEXT DEFAULT 'student'")
    except sqlite3.OperationalError:
        pass  # column already exists

    cur.execute("""
        CREATE TABLE IF NOT EXISTS scores (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            score INTEGER NOT NULL,
            total_rounds INTEGER NOT NULL,
            played_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS classes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            code TEXT UNIQUE NOT NULL,
            teacher_id INTEGER NOT NULL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (teacher_id) REFERENCES users (id)
        )
    """)

    cur.execute("""
        CREATE TABLE IF NOT EXISTS class_members (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            class_id INTEGER NOT NULL,
            user_id INTEGER NOT NULL,
            joined_at TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE (class_id, user_id),
            FOREIGN KEY (class_id) REFERENCES classes (id),
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    """)

    conn.commit()
    conn.close()


def create_user(username, password_hash, role="student"):
    if role not in ("student", "teacher"):
        role = "student"
    conn = get_connection()
    try:
        conn.execute(
            "INSERT INTO users (username, password_hash, role) VALUES (?, ?, ?)",
            (username, password_hash, role),
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False  # username already exists
    finally:
        conn.close()


def get_user_by_username(username):
    conn = get_connection()
    user = conn.execute(
        "SELECT * FROM users WHERE username = ?", (username,)
    ).fetchone()
    conn.close()
    return user


def get_user_by_id(user_id):
    conn = get_connection()
    user = conn.execute(
        "SELECT * FROM users WHERE id = ?", (user_id,)
    ).fetchone()
    conn.close()
    return user


def set_vip_status(username, is_vip):
    conn = get_connection()
    conn.execute(
        "UPDATE users SET is_vip = ? WHERE username = ?", (1 if is_vip else 0, username)
    )
    conn.commit()
    conn.close()


def set_user_emoji(user_id, emoji):
    conn = get_connection()
    conn.execute(
        "UPDATE users SET emoji = ? WHERE id = ?", (emoji, user_id)
    )
    conn.commit()
    conn.close()


# ---------------------------------------------------------------
# Admin helper functions (used by admin.py)
# ---------------------------------------------------------------

def get_all_users():
    conn = get_connection()
    rows = conn.execute("""
        SELECT users.id, users.username, users.is_vip, users.emoji, users.created_at,
               COUNT(scores.id) AS games_played,
               MAX(scores.score) AS best_score
        FROM users
        LEFT JOIN scores ON scores.user_id = users.id
        GROUP BY users.id
        ORDER BY users.created_at DESC
    """).fetchall()
    conn.close()
    return rows


def delete_user(user_id):
    conn = get_connection()
    # If this user is a teacher, remove their classes (and those classes' members) too
    owned = conn.execute("SELECT id FROM classes WHERE teacher_id = ?", (user_id,)).fetchall()
    for row in owned:
        conn.execute("DELETE FROM class_members WHERE class_id = ?", (row["id"],))
    conn.execute("DELETE FROM classes WHERE teacher_id = ?", (user_id,))
    conn.execute("DELETE FROM class_members WHERE user_id = ?", (user_id,))
    conn.execute("DELETE FROM scores WHERE user_id = ?", (user_id,))
    conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
    conn.commit()
    conn.close()


# ---------------------------------------------------------------
# Class mode helper functions
# ---------------------------------------------------------------

# No 0/O/1/I so codes are easy to read out loud and type
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def generate_class_code(conn):
    while True:
        code = "".join(secrets.choice(CODE_ALPHABET) for _ in range(6))
        exists = conn.execute("SELECT 1 FROM classes WHERE code = ?", (code,)).fetchone()
        if not exists:
            return code


def create_class(teacher_id, name):
    conn = get_connection()
    code = generate_class_code(conn)
    cur = conn.execute(
        "INSERT INTO classes (name, code, teacher_id) VALUES (?, ?, ?)",
        (name, code, teacher_id),
    )
    conn.commit()
    class_id = cur.lastrowid
    conn.close()
    return class_id, code


def get_class(class_id):
    conn = get_connection()
    row = conn.execute("""
        SELECT classes.*, users.username AS teacher_name, users.emoji AS teacher_emoji
        FROM classes JOIN users ON users.id = classes.teacher_id
        WHERE classes.id = ?
    """, (class_id,)).fetchone()
    conn.close()
    return row


def get_class_by_code(code):
    conn = get_connection()
    row = conn.execute("SELECT * FROM classes WHERE code = ?", (code,)).fetchone()
    conn.close()
    return row


def get_classes_for_teacher(teacher_id):
    conn = get_connection()
    rows = conn.execute("""
        SELECT classes.id, classes.name, classes.code, classes.created_at,
               COUNT(class_members.id) AS student_count
        FROM classes
        LEFT JOIN class_members ON class_members.class_id = classes.id
        WHERE classes.teacher_id = ?
        GROUP BY classes.id
        ORDER BY classes.created_at DESC
    """, (teacher_id,)).fetchall()
    conn.close()
    return rows


def get_classes_for_student(user_id):
    conn = get_connection()
    rows = conn.execute("""
        SELECT classes.id, classes.name, classes.code,
               users.username AS teacher_name, users.emoji AS teacher_emoji
        FROM class_members
        JOIN classes ON classes.id = class_members.class_id
        JOIN users ON users.id = classes.teacher_id
        WHERE class_members.user_id = ?
        ORDER BY class_members.joined_at DESC
    """, (user_id,)).fetchall()
    conn.close()
    return rows


def is_class_member(class_id, user_id):
    conn = get_connection()
    row = conn.execute(
        "SELECT 1 FROM class_members WHERE class_id = ? AND user_id = ?",
        (class_id, user_id),
    ).fetchone()
    conn.close()
    return row is not None


def join_class(class_id, user_id):
    conn = get_connection()
    try:
        conn.execute(
            "INSERT INTO class_members (class_id, user_id) VALUES (?, ?)",
            (class_id, user_id),
        )
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False  # already a member
    finally:
        conn.close()


def remove_class_member(class_id, user_id):
    conn = get_connection()
    conn.execute(
        "DELETE FROM class_members WHERE class_id = ? AND user_id = ?",
        (class_id, user_id),
    )
    conn.commit()
    conn.close()


def delete_class(class_id):
    conn = get_connection()
    conn.execute("DELETE FROM class_members WHERE class_id = ?", (class_id,))
    conn.execute("DELETE FROM classes WHERE id = ?", (class_id,))
    conn.commit()
    conn.close()


def get_class_progress(class_id):
    """One row per student in the class, with their quiz stats.
    Students who haven't played yet still appear (games_played = 0)."""
    conn = get_connection()
    rows = conn.execute("""
        SELECT users.id, users.username, users.emoji, users.is_vip,
               COUNT(scores.id) AS games_played,
               MAX(scores.score) AS best_score,
               MAX(scores.total_rounds) AS total_rounds,
               ROUND(100.0 * SUM(scores.score) / NULLIF(SUM(scores.total_rounds), 0)) AS avg_pct,
               MAX(scores.played_at) AS last_played
        FROM class_members
        JOIN users ON users.id = class_members.user_id
        LEFT JOIN scores ON scores.user_id = users.id
        WHERE class_members.class_id = ?
        GROUP BY users.id
        ORDER BY best_score DESC, users.username ASC
    """, (class_id,)).fetchall()
    conn.close()
    return rows


def get_all_scores():
    conn = get_connection()
    rows = conn.execute("""
        SELECT scores.id, scores.score, scores.total_rounds, scores.played_at,
               users.username
        FROM scores
        JOIN users ON users.id = scores.user_id
        ORDER BY scores.played_at DESC
    """).fetchall()
    conn.close()
    return rows


def delete_score(score_id):
    conn = get_connection()
    conn.execute("DELETE FROM scores WHERE id = ?", (score_id,))
    conn.commit()
    conn.close()


def update_score(score_id, new_score):
    conn = get_connection()
    conn.execute("UPDATE scores SET score = ? WHERE id = ?", (new_score, score_id))
    conn.commit()
    conn.close()


def save_score(user_id, score, total_rounds):
    conn = get_connection()
    conn.execute(
        "INSERT INTO scores (user_id, score, total_rounds) VALUES (?, ?, ?)",
        (user_id, score, total_rounds),
    )
    conn.commit()
    conn.close()


def get_leaderboard(limit=20):
    """Returns each user's best score, ranked highest first."""
    conn = get_connection()
    rows = conn.execute("""
        SELECT users.username,
               users.is_vip,
               users.emoji,
               MAX(scores.score) AS best_score,
               scores.total_rounds
        FROM scores
        JOIN users ON users.id = scores.user_id
        GROUP BY users.id
        ORDER BY best_score DESC
        LIMIT ?
    """, (limit,)).fetchall()
    conn.close()
    return rows


init_db()  # make sure tables exist as soon as the app starts


# ---------------------------------------------------------------
# Auth routes (formerly auth.py)
# ---------------------------------------------------------------

@app.route("/")
def home():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        confirm = request.form.get("confirm_password", "")

        if not username or not password:
            flash("Username and password are required.")
            return redirect(url_for("register"))

        if password != confirm:
            flash("Passwords do not match.")
            return redirect(url_for("register"))

        role = request.form.get("role", "student")
        if role not in ("student", "teacher"):
            role = "student"

        password_hash = generate_password_hash(password)
        success = create_user(username, password_hash, role)

        if not success:
            flash("That username is already taken.")
            return redirect(url_for("register"))

        flash("Account created! Please log in.")
        return redirect(url_for("login"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        user = get_user_by_username(username)

        if user is None or not check_password_hash(user["password_hash"], password):
            flash("Incorrect username or password.")
            return redirect(url_for("login"))

        session["user_id"] = user["id"]
        session["username"] = user["username"]
        session["is_vip"] = bool(user["is_vip"])
        session["emoji"] = user["emoji"] or "🙂"
        session["role"] = user["role"] or "student"
        return redirect(url_for("dashboard"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


@app.route("/dashboard")
def dashboard():
    if "user_id" not in session:
        return redirect(url_for("login"))
    return render_template("dashboard.html", username=session["username"],
                            is_vip=session.get("is_vip", False),
                            emoji=session.get("emoji", "🙂"),
                            role=session.get("role", "student"))


@app.route("/set_emoji", methods=["POST"])
def set_emoji():
    if "user_id" not in session:
        return redirect(url_for("login"))

    emoji = request.form.get("emoji", "").strip()
    # Keep it to a single emoji/character - simple safety limit, not
    # strict emoji validation (that's a rabbit hole not worth it here).
    if emoji:
        emoji = emoji[:4]
        set_user_emoji(session["user_id"], emoji)
        session["emoji"] = emoji

    return redirect(url_for("dashboard"))


# ---------------------------------------------------------------
# Class mode routes
#   Teachers: create classes, see each student's progress, remove
#             students, delete classes.
#   Students: join with a 6-character code, see their classes, leave.
# Every route re-checks the role/ownership on the server - hiding a
# button in the HTML is not enough on its own.
# ---------------------------------------------------------------

@app.route("/classes")
def classes_page():
    if "user_id" not in session:
        return redirect(url_for("login"))

    role = session.get("role", "student")
    if role == "teacher":
        classes = get_classes_for_teacher(session["user_id"])
    else:
        classes = get_classes_for_student(session["user_id"])

    return render_template("classes.html", role=role, classes=classes,
                            username=session["username"])


@app.route("/classes/create", methods=["POST"])
def classes_create():
    if "user_id" not in session:
        return redirect(url_for("login"))
    if session.get("role") != "teacher":
        flash("Only teachers can create classes.")
        return redirect(url_for("classes_page"))

    name = request.form.get("name", "").strip()[:60]
    if not name:
        flash("Please give your class a name.")
        return redirect(url_for("classes_page"))

    class_id, code = create_class(session["user_id"], name)
    flash(f"Class created! Share this code with your students: {code}")
    return redirect(url_for("class_detail", class_id=class_id))


@app.route("/classes/join", methods=["POST"])
def classes_join():
    if "user_id" not in session:
        return redirect(url_for("login"))
    if session.get("role") != "student":
        flash("Only student accounts can join a class.")
        return redirect(url_for("classes_page"))

    code = request.form.get("code", "").strip().upper()
    cls = get_class_by_code(code)
    if cls is None:
        flash("No class found with that code. Check it and try again.")
        return redirect(url_for("classes_page"))

    if join_class(cls["id"], session["user_id"]):
        flash(f"You joined {cls['name']}!")
    else:
        flash("You're already in that class.")
    return redirect(url_for("class_detail", class_id=cls["id"]))


@app.route("/classes/<int:class_id>")
def class_detail(class_id):
    if "user_id" not in session:
        return redirect(url_for("login"))

    cls = get_class(class_id)
    if cls is None:
        flash("That class doesn't exist.")
        return redirect(url_for("classes_page"))

    role = session.get("role", "student")
    is_owner = role == "teacher" and cls["teacher_id"] == session["user_id"]
    is_member = role == "student" and is_class_member(class_id, session["user_id"])

    # Only the owning teacher or a member student may open the page
    if not (is_owner or is_member):
        flash("You don't have access to that class.")
        return redirect(url_for("classes_page"))

    members = get_class_progress(class_id)
    return render_template("class_detail.html", cls=cls, members=members,
                            is_owner=is_owner, my_id=session["user_id"])


@app.route("/classes/<int:class_id>/remove/<int:user_id>", methods=["POST"])
def class_remove_student(class_id, user_id):
    if "user_id" not in session:
        return redirect(url_for("login"))
    cls = get_class(class_id)
    if cls is None or session.get("role") != "teacher" or cls["teacher_id"] != session["user_id"]:
        flash("You don't have permission to do that.")
        return redirect(url_for("classes_page"))

    remove_class_member(class_id, user_id)
    flash("Student removed from the class.")
    return redirect(url_for("class_detail", class_id=class_id))


@app.route("/classes/<int:class_id>/leave", methods=["POST"])
def class_leave(class_id):
    if "user_id" not in session:
        return redirect(url_for("login"))
    remove_class_member(class_id, session["user_id"])
    flash("You left the class.")
    return redirect(url_for("classes_page"))


@app.route("/classes/<int:class_id>/delete", methods=["POST"])
def class_delete(class_id):
    if "user_id" not in session:
        return redirect(url_for("login"))
    cls = get_class(class_id)
    if cls is None or session.get("role") != "teacher" or cls["teacher_id"] != session["user_id"]:
        flash("You don't have permission to do that.")
        return redirect(url_for("classes_page"))

    delete_class(class_id)
    flash("Class deleted.")
    return redirect(url_for("classes_page"))


# ---------------------------------------------------------------
# Leaderboard routes (formerly leaderboard.py)
# ---------------------------------------------------------------

@app.route("/leaderboard")
def leaderboard_page():
    return render_template("leaderboard.html")


# ---------------------------------------------------------------
# Sign dictionary
#   dictionary.json (made by build_dictionary.py) lists the signs. For each
#   one the page shows the first media it finds in static/signs/:
#       <slug>.mp4 / .webm   video
#       <slug>.jpg/.png/...  photo
#       <slug>_ref.png       hand map drawn from your own recordings
#   <slug> = label in lowercase, other characters turned into "_".
# ---------------------------------------------------------------

DICTIONARY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dictionary.json")
VIDEO_EXTS = (".mp4", ".webm")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".gif", ".webp")


def slugify(label):
    return re.sub(r"[^a-z0-9]+", "_", str(label).lower()).strip("_")


def _find_media(slug, exts):
    folder = os.path.join(app.static_folder or "", "signs")
    for ext in exts:
        if os.path.exists(os.path.join(folder, slug + ext)):
            return f"signs/{slug}{ext}"
    return None


def load_dictionary():
    """Reads dictionary.json and attaches whichever media files exist.
    A missing or broken file just gives an empty list, never a crash."""
    try:
        with open(DICTIONARY_PATH, encoding="utf-8") as f:
            raw = json.load(f)
    except (OSError, ValueError):
        return []

    entries = []
    for e in raw:
        if not isinstance(e, dict) or "label" not in e:
            continue
        slug = slugify(e["label"])
        entries.append({
            "label": str(e["label"]),
            "category": e.get("category", "word"),
            "description": e.get("description", "") or "",
            "related": [str(r) for r in e.get("related", []) or []],
            "video": _find_media(slug, VIDEO_EXTS),
            "photo": _find_media(slug, IMAGE_EXTS),
            "ref": _find_media(slug + "_ref", (".png",)),
        })
    return entries


@app.route("/dictionary")
def dictionary_page():
    if "user_id" not in session:
        return redirect(url_for("login"))
    return render_template("dictionary.html", entries=load_dictionary())


@app.route("/api/leaderboard")
def leaderboard_data():
    rows = get_leaderboard(limit=20)
    data = [
        {
            "rank": i + 1,
            "username": row["username"],
            "best_score": row["best_score"],
            "total_rounds": row["total_rounds"],
            "is_vip": bool(row["is_vip"]),
            "emoji": row["emoji"] or "🙂",
        }
        for i, row in enumerate(rows)
    ]
    return jsonify(data)


if __name__ == "__main__":
    app.run(debug=False, port=5002)
