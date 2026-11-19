"""
SignLearn - Admin Panel
----------------------------
A password-protected admin panel to manage the SignLearn database:
    - View all registered users
    - Grant / revoke VIP status
    - Delete user accounts
    - View all quiz scores (leaderboard entries)
    - Edit or delete individual scores

Reuses the same database as auth.py (signlearn.db) via a plain Python
import - no HTTP calls between them.

SETUP:
    pip install flask

RUN:
    python admin.py

Then open your browser to:
    http://127.0.0.1:5005

Default admin password is "admin123" - CHANGE THIS before showing
your project to anyone else. See ADMIN_PASSWORD below.
"""

from flask import Flask, render_template, request, redirect, url_for, session, flash
import auth  # reuses auth.py's database functions directly

ADMIN_PASSWORD = "admin123"  # CHANGE THIS

app = Flask(__name__)
app.secret_key = "signlearn-admin-secret-change-this"  # separate from user sessions on purpose


def admin_required(view_func):
    """Simple decorator: redirect to admin login if not authenticated as admin."""
    def wrapper(*args, **kwargs):
        if not session.get("is_admin"):
            return redirect(url_for("admin_login"))
        return view_func(*args, **kwargs)
    wrapper.__name__ = view_func.__name__
    return wrapper


@app.route("/")
def home():
    return redirect(url_for("admin_dashboard"))


@app.route("/login", methods=["GET", "POST"])
def admin_login():
    if request.method == "POST":
        password = request.form.get("password", "")
        if password == ADMIN_PASSWORD:
            session["is_admin"] = True
            return redirect(url_for("admin_dashboard"))
        flash("Incorrect admin password.")
        return redirect(url_for("admin_login"))

    return render_template("admin_login.html")


@app.route("/logout")
def admin_logout():
    session.clear()
    return redirect(url_for("admin_login"))


@app.route("/dashboard")
@admin_required
def admin_dashboard():
    users = auth.get_all_users()
    scores = auth.get_all_scores()
    return render_template("admin_dashboard.html", users=users, scores=scores)


@app.route("/toggle_vip/<int:user_id>/<username>")
@admin_required
def toggle_vip(user_id, username):
    user = auth.get_user_by_id(user_id)
    if user:
        auth.set_vip_status(username, not bool(user["is_vip"]))
    return redirect(url_for("admin_dashboard"))


@app.route("/delete_user/<int:user_id>")
@admin_required
def remove_user(user_id):
    auth.delete_user(user_id)
    return redirect(url_for("admin_dashboard"))


@app.route("/delete_score/<int:score_id>")
@admin_required
def remove_score(score_id):
    auth.delete_score(score_id)
    return redirect(url_for("admin_dashboard"))


@app.route("/update_score/<int:score_id>", methods=["POST"])
@admin_required
def edit_score(score_id):
    new_score = request.form.get("score", "").strip()
    if new_score.isdigit():
        auth.update_score(score_id, int(new_score))
    return redirect(url_for("admin_dashboard"))


if __name__ == "__main__":
    app.run(debug=False, port=5005)
