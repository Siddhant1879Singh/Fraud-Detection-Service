"""One-command deploy helper: checks IEEE-CIS artifacts, builds demo samples, commits, and pushes.

First time:   python scripts/deploy.py https://github.com/YOUR_USERNAME/fraud-detection.git
Next times:   python scripts/deploy.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    print("  $", " ".join(cmd))
    r = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    if r.stdout.strip():
        print("   ", r.stdout.strip().replace("\n", "\n    "))
    if r.returncode != 0 and check:
        print(r.stderr.strip())
        sys.exit(f"\nFAILED: {' '.join(cmd)}")
    return r


def main() -> None:
    url = sys.argv[1] if len(sys.argv) > 1 else None

    print("1/4 Checking artifacts")
    for f in ("artifacts/metadata.json", "artifacts/preprocessor.joblib"):
        if not (ROOT / f).exists():
            sys.exit(f"MISSING {f}. Train the model first (python -m fraud.train ...).")
    if not ((ROOT / "artifacts/model.json").exists() or (ROOT / "artifacts/model.joblib").exists()):
        sys.exit("MISSING artifacts/model.json or artifacts/model.joblib. Train the model first.")

    for f in ("artifacts/model.json", "artifacts/model.joblib", "artifacts/preprocessor.joblib"):
        p = ROOT / f
        if p.exists() and p.stat().st_size > 90 * 1024 * 1024:
            sys.exit(f"{f} is over 90 MB; GitHub would reject it.")

    if run(["git", "--version"], check=False).returncode != 0:
        sys.exit("Git is not installed.")

    if (ROOT / "data/train_transaction.csv").exists():
        print("2/4 Building demo samples from IEEE-CIS dataset")
        run([sys.executable, "scripts/make_samples.py"])
    else:
        print("2/4 Skipping sample generation (data/train_transaction.csv not found locally)")

    print("3/4 Committing")
    if not (ROOT / ".git").exists():
        run(["git", "init"])
    run(["git", "branch", "-M", "main"])
    run(["git", "add", "-A"])
    tracked = run(["git", "ls-files"]).stdout.split()
    if any(t.endswith(".csv") or t == ".env" for t in tracked):
        sys.exit("Refusing to continue: CSV dataset or .env would be uploaded. Check .gitignore.")
    if "artifacts/preprocessor.joblib" not in tracked:
        sys.exit("artifacts/preprocessor.joblib is not being tracked. Check .gitignore.")
    if run(["git", "diff", "--cached", "--quiet"], check=False).returncode != 0:
        c = run(["git", "commit", "-m", "Deploy IEEE-CIS fraud detection service"], check=False)
        if c.returncode != 0:
            print(c.stderr.strip())
            sys.exit("\nGit commit failed. Ensure git user.name and user.email are configured.")
    else:
        print("    nothing new to commit")

    print("4/4 Pushing to GitHub")
    has_origin = run(["git", "remote", "get-url", "origin"], check=False).returncode == 0
    if url:
        run(["git", "remote", "set-url" if has_origin else "add", "origin", url])
    elif not has_origin:
        sys.exit("First time: pass your repo URL as an argument.")
    run(["git", "push", "-u", "origin", "main"])
    print("\nDONE. Render will now build and deploy.")


if __name__ == "__main__":
    main()
