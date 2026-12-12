"""Opt-in local classroom station. The ordinary app does not import this package."""
import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from .web import ROOT, install, preflight
from research.engineering.regression import ENV


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--check", action="store_true", help="check login, preview and local pages")
    checks.add_argument("--check-login", action="store_true", help="check the login station without private preview assets")
    checks.add_argument("--check-observer", action="store_true", help="check only the optional preview worker")
    parser.add_argument("--port", type=int, default=5088, help="local port (default 5088)")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Choose a port between 1 and 65535.")
    os.chdir(ROOT)
    if args.check_observer:
        error = preflight()
        if error:
            raise SystemExit(error)
        print("Phase 7 observer ready.")
        return
    with TemporaryDirectory(prefix="dfa8-") as directory:
        os.environ.update(ENV, DFA_ENROLL_DIR=str(Path(directory) / "enrollments"),
                          DFA_TRIAL_LOG=str(Path(directory) / "unused"))
        from app import app
        from detector_runtime import community_model

        community_model()
        error = "Observer check skipped." if args.check_login else preflight()
        install(app, error, port=args.port)
        app.config["TRUSTED_HOSTS"] = ["127.0.0.1", "localhost"]
        with app.test_client() as client:
            for path in ("/", "/liveness", "/observer"):
                if client.get(path).status_code != 200:
                    raise SystemExit("Page check failed at " + path)
        print("Login ready (CPU, Community, roll, temporary enrollment).", flush=True)
        print(error or "Phase 7 observer ready.", flush=True)
        if args.check_login:
            return
        if args.check:
            raise SystemExit(1 if error else 0)
        app.run(host="127.0.0.1", port=args.port, debug=False, use_reloader=False, threaded=True)


if __name__ == "__main__":
    main()
