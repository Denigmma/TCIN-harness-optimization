"""Decode small participant attachments into provider-ready image and text parts."""

import base64
import binascii
import io
import os
import subprocess
import sys
import zipfile
from pathlib import Path

from defusedxml import ElementTree
from PIL import Image
from pypdf import PdfReader

MAX_BYTES = 3 * 1024 * 1024
MAX_TEXT = 20000
SUPPORTED = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".pdf",
    ".docx",
    ".txt",
    ".md",
    ".csv",
    ".tsv",
}


def document_text(suffix, data):
    """Extract bounded plain text from an uploaded document."""
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(data), strict=True)
        if reader.is_encrypted or len(reader.pages) > 24:
            raise ValueError("Разрешены PDF без пароля, до 24 страниц.")
        parts = []
        for page in reader.pages:
            parts.append(page.extract_text() or "")
            if sum(map(len, parts)) > MAX_TEXT:
                raise ValueError("Документ длиннее 20 000 символов.")
        return "\n".join(parts)
    if suffix == ".docx":
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entry = archive.getinfo("word/document.xml")
            if entry.file_size > 3_000_000 or entry.flag_bits & 0x1:
                raise ValueError("Слишком большой или зашифрованный DOCX.")
            document = ElementTree.fromstring(archive.read(entry))
            ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
            return "\n".join(
                "".join(t.text or "" for t in p.iter(ns + "t"))
                for p in document.iter(ns + "p")
            )
    return data.decode("utf-8-sig")


def prepare_file(name, body):
    """Validate the file and strip image metadata before passing it to both arms."""
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED or Path(name).name != name or "\\" in name:
        raise ValueError(
            "Поддерживаются TXT, MD, CSV, TSV, PDF, DOCX, PNG, JPEG и WebP."
        )
    try:
        raw = base64.b64decode(body, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("Файл повреждён.") from exc
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("Размер каждого файла должен быть от 1 байта до 3 МБ.")
    if suffix in {".png", ".jpg", ".jpeg", ".webp"}:
        try:
            with Image.open(io.BytesIO(raw), formats=["PNG", "JPEG", "WEBP"]) as source:
                if source.width * source.height > 12_000_000:
                    raise ValueError("Изображение превышает 12 мегапикселей.")
                source.thumbnail((1600, 1600))
                clean = source.convert("RGB")
                stream = io.BytesIO()
                clean.save(stream, format="JPEG", quality=85)
        except (OSError, Image.DecompressionBombError) as exc:
            raise ValueError("Изображение не читается.") from exc
        encoded = base64.b64encode(stream.getvalue()).decode("ascii")
        return {
            "name": name,
            "mime_type": "image/jpeg",
            "data_url": "data:image/jpeg;base64," + encoded,
        }
    if suffix in {".pdf", ".docx"}:
        try:
            parsed = subprocess.run(
                [sys.executable, str(Path(__file__).resolve()), suffix],
                input=raw,
                capture_output=True,
                timeout=12,
                check=True,
            )
            text = parsed.stdout.decode("utf-8")
        except (subprocess.SubprocessError, UnicodeError) as exc:
            raise ValueError("Документ не читается или превышает ограничения.") from exc
    else:
        try:
            text = document_text(suffix, raw)
        except UnicodeDecodeError as exc:
            raise ValueError("Текстовый файл должен быть в UTF-8.") from exc
    if not text.strip():
        raise ValueError(
            "В документе нет текста. Скан можно отправить как изображение."
        )
    if len(text) > MAX_TEXT:
        raise ValueError("Документ длиннее 20 000 символов.")
    return {"name": name, "text": text}


if __name__ == "__main__":
    if os.name == "posix":
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (8, 9))
        if sys.platform == "linux":
            resource.setrlimit(resource.RLIMIT_AS, (512 << 20, 512 << 20))
    result = document_text(sys.argv[1], sys.stdin.buffer.read(MAX_BYTES + 1))
    if len(result) > MAX_TEXT:
        sys.exit(2)
    sys.stdout.buffer.write(result.encode("utf-8"))
