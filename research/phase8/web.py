"""Optional local routes. The login session never carries preview state."""
from dataclasses import dataclass
import json
import os
from pathlib import Path
from secrets import token_urlsafe
import subprocess
import sys
from threading import Lock
from time import monotonic

from flask import Blueprint, jsonify, render_template, request

ROOT = Path(__file__).resolve().parents[2]
WORKER = [sys.executable, "-B", "-X", "utf8", "-m", "research.phase8.worker"]
LIMIT = 12 * 1024 * 1024
TTL = 90


def worker_env():
    # Use the optional library only in a short-lived process. No app imports there.
    env = {k: v for k, v in os.environ.items() if not k.startswith("DFA_")}
    env.update(PYTHONPATH=str(ROOT / ".runtime/phase6/lib"), PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="1",
               VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    return env


def worker_options():
    # PyTorch's OpenMP fork callback can abort on macOS before exec. CPython 3.11
    # uses posix_spawn there with no chdir and close_fds=False. The launcher
    # sets cwd to ROOT and the worker closes any inherited descriptors on entry.
    if sys.platform == "darwin" and Path.cwd().resolve() == ROOT:
        return dict(env=worker_env(), close_fds=False)
    return dict(env=worker_env(), cwd=ROOT)


def preflight():
    try:
        result = subprocess.run([*WORKER, "--check"], **worker_options(), stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                encoding="utf-8", errors="replace", timeout=30)
        if result.returncode == 0:
            return None
        if result.stdout.strip():
            return result.stdout.strip()
        if "Can't open SHM" in result.stderr:
            return ("The preview could not start its local processing library. "
                    "Run the station in a regular terminal with shared memory available.")
    except (OSError, subprocess.TimeoutExpired):
        pass
    return "Check Python 3.11 and the preview files in the README, then restart."


@dataclass
class Attempt:
    token: str
    expires: float
    used: bool = False
    cancelled: bool = False
    process: subprocess.Popen | None = None

    def cancel(self):
        self.cancelled = True
        process = self.process
        if process is not None:
            process.kill()


def run_worker(attempt, body):
    with subprocess.Popen(WORKER, **worker_options(), stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        attempt.process = proc
        try:
            if attempt.cancelled:
                proc.kill()
                return {"error": "Cancelled."}
            out, _ = proc.communicate(body, timeout=min(20, max(0, attempt.expires - monotonic())))
            if proc.returncode == 0:
                return json.loads(out)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
        finally:
            attempt.process = None
    return {"error": "Observer unavailable. Clear and check the research setup."}


def install(app, unavailable=None, *, port=5088):
    # Browser cookies are shared between ports on the same host.
    cookie = f"dfa8_observer_{port}"
    app.config.update(PHASE8=True, PHASE8_AVAILABLE=not unavailable, SESSION_COOKIE_NAME=f"dfa8_login_{port}")
    preview = Blueprint("preview", __name__, url_prefix="/observer")
    attempts = {}  # Random browser keys and one-use capabilities only.
    lock = Lock()
    worker_slot = Lock()

    @preview.before_request
    def guard():
        if request.method != "POST":
            return
        if request.headers.get("Origin") != request.host_url.rstrip("/") or not request.is_json:
            return jsonify(error="Use this station's research page."), 403
        if unavailable:
            return jsonify(error=unavailable), 503
        if not request.content_length or request.content_length > LIMIT:
            return jsonify(error="Empty or oversized recording."), 413

    @preview.after_request
    def protect(response):
        response.cache_control.no_store = True
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
        response.headers["Permissions-Policy"] = "camera=(self), microphone=()"
        return response

    @preview.get("")
    def page():
        return render_template("observer.html", unavailable=unavailable)

    @preview.post("/begin")
    def begin():
        now = monotonic()
        with lock:
            for key in list(attempts):
                if key == request.cookies.get(cookie) or now >= attempts[key].expires:
                    attempts.pop(key).cancel()
            if len(attempts) >= 16:
                return jsonify(error="Station busy. Try again shortly."), 429
            key = token_urlsafe()
            attempt = Attempt(token_urlsafe(), now + TTL)
            attempts[key] = attempt
        response = jsonify(id=attempt.token)
        response.set_cookie(cookie, key, max_age=TTL, path="/observer", httponly=True, samesite="Strict")
        return response

    def find(key):
        a = attempts.get(key)
        if a and a.token == request.headers.get("X-Attempt"):
            return a

    @preview.post("/cancel")
    def cancel():
        key = request.cookies.get(cookie)
        with lock:
            if find(key):
                attempts.pop(key).cancel()
        return "", 204

    @preview.post("/replay")
    def replay():
        key = request.cookies.get(cookie)
        with lock:
            a = find(key)
            if not a or a.used or monotonic() >= a.expires:
                return jsonify(error="Expired or already used. Start again."), 409
            if not worker_slot.acquire(blocking=False):
                attempts.pop(key)
                return jsonify(error="Preview busy. Retry after the other recording finishes."), 429
            a.used = True
        try:
            body = request.get_data(cache=False)
            if a.cancelled or monotonic() >= a.expires:
                return jsonify(error="Attempt ended. Start again."), 409
            result = run_worker(a, body)
            if a.cancelled or monotonic() >= a.expires:
                return jsonify(error="Attempt ended. Start again."), 409
            return jsonify(result), 422 if "error" in result else 200
        except (ValueError, OSError, subprocess.SubprocessError):
            return jsonify(error="Observer unavailable. Check the research setup."), 503
        finally:
            with lock:
                attempts.pop(key, None)
                worker_slot.release()

    app.register_blueprint(preview)
