import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> None:
    for script in sorted((ROOT / "scripts").glob("*.py")):
        print(f"running {script.name}", flush=True)
        subprocess.run([sys.executable, str(script)], check=True, cwd=ROOT)


if __name__ == "__main__":
    main()
