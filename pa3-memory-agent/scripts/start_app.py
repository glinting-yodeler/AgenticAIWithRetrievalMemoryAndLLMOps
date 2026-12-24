from pathlib import Path
import subprocess
import sys


def main() -> None:
    app_path = Path(__file__).resolve().parent.parent / "pa-3-chat.py"
    command = [sys.executable, "-m", "streamlit", "run", str(app_path), *sys.argv[1:]]
    raise SystemExit(subprocess.run(command).returncode)


if __name__ == "__main__":
    main()
