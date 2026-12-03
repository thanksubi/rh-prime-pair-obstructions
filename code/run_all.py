"""Single-command runner for the Version 4 reproducibility bundle."""
import subprocess, sys, os

def run(path):
    print(f"==> Running {path} ...")
    subprocess.run([sys.executable, path], check=True)

if __name__ == "__main__":
    run(os.path.join("verification", "verify_v4_assertions.py"))
    if "--all-exploratory" in sys.argv:
        for fn in sorted(os.listdir("exploratory")):
            if fn.endswith(".py"):
                run(os.path.join("exploratory", fn))
    print("Version 4 suite completed cleanly.")
