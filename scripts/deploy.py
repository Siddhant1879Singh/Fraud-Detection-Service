"""One-command deploy helper: checks files, makes demo samples, commits and pushes to GitHub.

First time:   python scripts/deploy.py https://github.com/YOUR_USERNAME/fraud-detection.git
Next times:   python scripts/deploy.py
Render redeploys automatically after every push.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(cmd, check=True):
    print("  $", " ".join(cmd))
    r = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True)
    if r.stdout.strip():
        print("   ", r.stdout.strip().replace("\n", "\n    "))
    if r.returncode != 0 and check:
        print(r.stderr.strip())
        sys.exit(f"\nFAILED: {' '.join(cmd)}")
    return r


def main():
    url = sys.argv[1] if len(sys.argv) > 1 else None

    print("1/4 Checking files")
    for f in ("artifacts/model.json", "artifacts/metadata.json"):
        if not (ROOT / f).exists():
            sys.exit(f"MISSING {f}. Train the model first (it creates the files in artifacts/).")
    if (ROOT / "artifacts/model.json").stat().st_size > 90 * 1024 * 1024:
        sys.exit("artifacts/model.json is over 90 MB; GitHub would reject it.")
    if not (ROOT / "data/creditcard.csv").exists():
        sys.exit("MISSING data/creditcard.csv (needed to build the demo samples).")
    if run(["git", "--version"], check=False).returncode != 0:
        sys.exit("Git is not installed. Install it from https://git-scm.com/download/win and retry.")

    print("2/4 Building demo samples from your data")
    run([sys.executable, "scripts/make_samples.py"])

    print("3/4 Committing")
    if not (ROOT / ".git").exists():
        run(["git", "init"])
    run(["git", "branch", "-M", "main"])
    run(["git", "add", "-A"])
    tracked = run(["git", "ls-files"]).stdout.split()
    if any(t.endswith("creditcard.csv") or t == ".env" for t in tracked):
        sys.exit("Refusing to continue: creditcard.csv or .env would be uploaded. Check .gitignore.")
    if "artifacts/model.json" not in tracked:
        sys.exit("artifacts/model.json is not being tracked. Check .gitignore.")
    if run(["git", "diff", "--cached", "--quiet"], check=False).returncode != 0:
        c = run(["git", "commit", "-m", "Deploy fraud detection service"], check=False)
        if c.returncode != 0:
            print(c.stderr.strip())
            sys.exit('\nGit needs your name/email once. Run these two commands, then run deploy again:\n'
                     '  git config --global user.name "Your Name"\n'
                     '  git config --global user.email "you@example.com"')
    else:
        print("    nothing new to commit")

    print("4/4 Pushing to GitHub")
    has_origin = run(["git", "remote", "get-url", "origin"], check=False).returncode == 0
    if url:
        run(["git", "remote", "set-url" if has_origin else "add", "origin", url])
    elif not has_origin:
        sys.exit("First time: give your repo URL, e.g.\n"
                 "  python scripts/deploy.py https://github.com/YOUR_USERNAME/fraud-detection.git")
    run(["git", "push", "-u", "origin", "main"])
    print("\nDONE. Render will now build and deploy (watch the Logs tab in the Render dashboard).")


if __name__ == "__main__":
    main()
