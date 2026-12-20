"""
Збірка Vite-фронтенду та запуск спільного сервера однією командою.
"""

import runpy
import shutil
import subprocess
import sys
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    npm = shutil.which("npm.cmd" if sys.platform == "win32" else "npm")
    if npm is None:
        sys.exit("Не знайдено npm. Встановіть Node.js і додайте його до PATH.")

    subprocess.run(
        [npm, "--prefix", "frontend", "run", "build"],
        cwd=root,
        check=True,
    )
    runpy.run_path(str(root / "server.py"), run_name="__main__")


if __name__ == "__main__":
    main()
