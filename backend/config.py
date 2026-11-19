"""
SignLearn - Shared Config
------------------------------
Holds values that need to be IDENTICAL across auth.py and quiz.py.

Right now that's just the Flask secret key: both apps must sign their
session cookies with the same key, or quiz.py won't be able to read
the "logged in" session that auth.py created (even though they run on
different ports, browsers share cookies across ports on the same
domain, as long as the signing key matches).

Change SECRET_KEY to something random before any real deployment.
"""

SECRET_KEY = "syakir2007"
