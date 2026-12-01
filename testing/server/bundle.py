"""Create a self-contained Kaggle pilot notebook from reviewed application sources."""

import argparse
import base64
import hashlib
import io
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[2]
PATTERNS = (
    "LICENSE",
    "pyproject.toml",
    "configs/actors.json",
    "configs/encoders.json",
    "configs/catalogue-retrieval.json",
    "src/tcin_harness/*.py",
    "src/tcin_model/*.py",
    "testing/server/__init__.py",
    "testing/server/app.py",
    "testing/server/store.py",
    "testing/server/export.py",
    "testing/server/report.py",
    "testing/server/pilot-cp312-constraints.txt",
    "testing/server/files.py",
    "testing/server/render.py",
    "testing/server/runtime.py",
    "testing/server/kaggle.py",
    "testing/server/static/app.js",
    "testing/server/static/index.html",
    "testing/server/static/style.css",
    "testing/server/static/vendor/katex/LICENSE",
    "testing/server/static/vendor/katex/katex.min.js",
    "testing/server/static/vendor/katex/katex.min.css",
    "testing/server/static/vendor/katex/fonts/*.woff2",
)


def source_bundle(root):
    """Only source, model registry, vendored renderer and license enter the archive."""
    stream = io.BytesIO()
    with ZipFile(stream, "w", compression=ZIP_DEFLATED, compresslevel=9) as out:
        for pattern in PATTERNS:
            paths = sorted(root.glob(pattern))
            if not paths:
                raise FileNotFoundError(pattern)
            for path in paths:
                if path.is_symlink() or path.resolve() != path:
                    raise ValueError(f"Unexpected symlink in pilot source: {path.name}")
                info = ZipInfo(path.relative_to(root).as_posix(), (2024, 1, 1, 0, 0, 0))
                info.compress_type = ZIP_DEFLATED
                out.writestr(info, path.read_bytes(), compresslevel=9)
    return stream.getvalue()


def build(destination):
    """Write the clean, unexecuted upload notebook with a reproducible source hash."""
    blob = source_bundle(ROOT)
    digest = hashlib.sha256(blob).hexdigest()
    cells = []

    def cell(kind, identifier, text, hidden=False):
        entry = {
            "id": identifier,
            "cell_type": kind,
            "metadata": {},
            "source": text.strip().splitlines(keepends=True),
        }
        if kind == "code":
            entry.update(execution_count=None, outputs=[])
        if hidden:
            entry["metadata"]["jupyter"] = {"source_hidden": True}
        cells.append(entry)

    cell(
        "markdown",
        "overview",
        """Пилот парного сравнения TCIN

В приватной сессии Kaggle запускаем FastAPI. Для проверки интерфейса достаточно деморежима. Чтобы использовать обученную TCIN, подключите сохранённые выходы обучающих ноутбуков через Add Input и выберите GPU. Участники работают с личными диалогами и могут вернуться к ним в следующую сессию по коду восстановления.""",
    )
    cell(
        "code",
        "settings",
        """
import os
from pathlib import Path

USE_TRAINED = False
ENABLE_LIVE = False
OPEN_TUNNEL = False
INSTALL_PACKAGES = True
RESTORE_SNAPSHOT = None
PROJECT_ROOT = Path(os.getenv("TCIN_PILOT_PROJECT", "/kaggle/temp/tcin-pilot-source"))
TEMPORARY = Path(os.getenv("TCIN_PILOT_TEMP", "/kaggle/temp/tcin-pilot-state"))
OUTPUT = Path(os.getenv("TCIN_PILOT_OUTPUT", "/kaggle/working"))
MOUNTED = Path(os.getenv("TCIN_PILOT_INPUT", "/kaggle/input"))
PORT = int(os.getenv("TCIN_PILOT_PORT", "8000"))
""",
    )
    cell(
        "markdown",
        "setup-intro",
        """Подготовка исходников

Внутри ноутбука лежит сжатая копия сервера, интерфейса, харнессов и TCIN. Распакуем её во временную папку и проверим контрольную сумму. Пакеты устанавливаются в среду текущей сессии.""",
    )
    cell(
        "code",
        "archive",
        f"ARCHIVE_SHA256 = {digest!r}\nARCHIVE = {base64.b64encode(blob).decode()!r}",
        True,
    )
    cell(
        "code",
        "setup",
        """
import base64
import hashlib
import io
import subprocess
import sys
import tomllib
from zipfile import ZipFile

payload = base64.b64decode(ARCHIVE, validate=True)
if hashlib.sha256(payload).hexdigest() != ARCHIVE_SHA256:
    raise ValueError("Pilot source archive checksum mismatch")
PROJECT = PROJECT_ROOT / ARCHIVE_SHA256[:16]
PROJECT.mkdir(parents=True, exist_ok=True)
with ZipFile(io.BytesIO(payload)) as bundle:
    bundle.extractall(PROJECT)
if INSTALL_PACKAGES:
    spec = tomllib.loads((PROJECT / "pyproject.toml").read_text())["project"]
    packages = list(spec["dependencies"])
    packages.extend(spec["optional-dependencies"]["claude"])
    if ENABLE_LIVE or USE_TRAINED:
        packages.extend(spec["optional-dependencies"]["model"])
    if OPEN_TUNNEL:
        packages.append("pyngrok>=9.1,<10")
    if not (ENABLE_LIVE or USE_TRAINED) and sys.version_info[:2] == (3, 12):
        packages.extend(["--constraint", str(PROJECT / "testing/server/pilot-cp312-constraints.txt")])
    subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *packages], check=True)
for source in (str(PROJECT / "src"), str(PROJECT)):
    if source not in sys.path:
        sys.path.insert(0, source)
print("Исходники готовы:", ARCHIVE_SHA256[:16])
""",
    )
    cell(
        "markdown",
        "run-intro",
        """Запуск сервера

Для работы с OpenRouter включите ENABLE_LIVE и разрешите ноутбуку использовать секрет OPENROUTER_API_KEY. Если нужен доступ для участников, включите OPEN_TUNNEL и добавьте NGROK_AUTHTOKEN в Kaggle Secrets. Приватная ссылка-приглашение действует в текущей сессии. Передайте её участникам самостоятельно и очистите вывод этой ячейки перед публикацией ноутбука.""",
    )
    cell(
        "code",
        "start",
        """
from testing.server.kaggle import PilotSession

previous = globals().get("pilot")
if previous is not None and previous.process is not None and previous.process.poll() is None:
    raise RuntimeError("Stop the running pilot before starting a new server")
pilot = PilotSession(project=PROJECT, temporary=TEMPORARY, output=OUTPUT, mounted=MOUNTED, port=PORT)
address = pilot.start(trained=USE_TRAINED, live=ENABLE_LIVE, tunnel=OPEN_TUNNEL, restore=RESTORE_SNAPSHOT)
print("Адрес пилота:", address)
print("Версии TCIN:", pilot.checkpoints or ["demo"])
""",
    )
    cell(
        "markdown",
        "backup-intro",
        """Сохранение диалогов

Пока работает сессия, сервер раз в минуту записывает согласованную копию базы в каталог вывода. Перед завершением выполните ячейку ниже и скачайте SQLite из приватного Output. В следующей сессии подключите сохранённый файл и укажите путь в RESTORE_SNAPSHOT. Также можно подключить приватный Output с единственным файлом tcin-pilot/pilot.sqlite3. После запуска сверьте свой диалог и число сообщений.""",
    )
    cell(
        "code",
        "backup",
        """
print("Снимок базы:", pilot.backup())
print("Последняя ошибка автосохранения:", pilot.last_backup_error)
""",
    )
    cell(
        "code",
        "stop",
        """
STOP_SESSION = False
if STOP_SESSION:
    pilot.close()
    print("Сервер остановлен. Итоговый снимок:", pilot.snapshot)
""",
    )
    book = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(book, ensure_ascii=False, indent=1) + "\n")
    return digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "notebooks/pilot.ipynb")
    args = parser.parse_args()
    print(build(args.output))
