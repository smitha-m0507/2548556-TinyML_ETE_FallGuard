"""Bounded temporary-file handling for API uploads."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import BinaryIO, Iterable, Optional


class UploadError(ValueError):
    """Base class for client-correctable upload problems."""


class UnsupportedUpload(UploadError):
    """Raised when an uploaded filename has an unsupported extension."""


class UploadTooLarge(UploadError):
    """Raised when an upload exceeds the configured byte limit."""


class EmptyUpload(UploadError):
    """Raised when an uploaded file has no content."""


def safe_upload_name(filename: Optional[str]) -> str:
    """Return a display-only basename, independent of client path separators."""
    supplied_name = filename or "upload"
    return supplied_name.replace("\\", "/").rsplit("/", 1)[-1] or "upload"


def save_upload_to_temporary_file(
    source: BinaryIO,
    filename: Optional[str],
    allowed_extensions: Iterable[str],
    max_bytes: int,
) -> tuple[Path, str]:
    """Stream an upload to a private temporary file while enforcing its size."""
    display_name = safe_upload_name(filename)
    suffix = Path(display_name).suffix.lower()
    supported = {extension.lower() for extension in allowed_extensions}
    if suffix not in supported:
        raise UnsupportedUpload(
            f"Unsupported file type. Accepted extensions: {', '.join(sorted(supported))}."
        )

    temporary_path: Optional[Path] = None
    total_bytes = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix="fallguard-upload-",
            suffix=suffix,
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            while True:
                chunk = source.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise UploadTooLarge("Uploaded file exceeds the configured size limit.")
                temporary_file.write(chunk)
        if total_bytes == 0:
            raise EmptyUpload("Uploaded file is empty.")
        return temporary_path, display_name
    except Exception:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
        raise


def remove_temporary_file(path: Path) -> None:
    """Remove an upload temporary file after processing."""
    path.unlink(missing_ok=True)
