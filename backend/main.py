"""
SignLearn - Main Launcher
------------------------------
Starts auth.py, quiz.py, and app.py together as separate processes,
so you only need to run ONE script instead of opening multiple
terminals manually.

Each script keeps running exactly as it does on its own - this just
launches and manages them:
    auth.py  -> http://127.0.0.1:5002  (login / dashboard / leaderboard)
    quiz.py  -> http://127.0.0.1:5001  (quiz game)
    app.py   -> http://127.0.0.1:5000  (standalone live recognizer)ppy

RUN:
    python main.py

This will:
    1. Start all three Flask apps in the background.
    2. Automatically open your browser to the login page.
    3. Keep running until you press Ctrl+C, at which point all
       three sub-processes are shut down together.

NOTE: Run this from the same folder where auth.py, quiz.py, and
app.py all live (e.g. your "backend" folder).
"""

import subprocess
import sys
import time
import webbrowser
import os

SCRIPTS = ["auth.py", "quiz.py", "app.py", "admin.py"]
MAIN_URL = "http://127.0.0.1:5002"  # opens straight to the login page

processes = []


def start_script(script_name):
    if not os.path.exists(script_name):
        print(f"WARNING: {script_name} not found in this folder - skipping.")
        return None

    print(f"Starting {script_name} ...")
    # Use the same Python interpreter that's running this launcher
    proc = subprocess.Popen([sys.executable, script_name])
    return proc


def main():
    print("=" * 50)
    print("SignLearn - Starting all services")
    print("=" * 50)

    for script in SCRIPTS:
        proc = start_script(script)
        if proc:
            processes.append(proc)
        time.sleep(1.5)  # small delay so servers don't collide on startup

    if not processes:
        print("No scripts were started. Check that auth.py, quiz.py, "
              "and app.py are in this folder.")
        return

    time.sleep(1)
    print(f"\nOpening browser to {MAIN_URL} ...")
    webbrowser.open(MAIN_URL)

    print("\nAll services running. Press Ctrl+C here to stop everything.\n")

    try:
        # Keep the launcher alive while the sub-processes run
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down all services...")
        for proc in processes:
            proc.terminate()
        for proc in processes:
            proc.wait()
        print("All services stopped.")


if __name__ == "__main__":
    main()
