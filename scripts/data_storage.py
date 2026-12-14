"""Local dataset storage. Never link writable training files to source inodes."""

import ctypes
import errno
import hashlib
import os
import shutil
import sys
from pathlib import Path


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def clone(src: Path, dst: Path) -> None:
    """Create an independent copy-on-write file. Destination must be absent."""
    if sys.platform != "darwin":
        raise OSError(errno.ENOTSUP, "clonefile unavailable")
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.clonefile(os.fsencode(src), os.fsencode(dst), 0):
        code = ctypes.get_errno()
        raise OSError(code, os.strerror(code), str(dst))


def copy_new(src: Path, dst: Path) -> None:
    """Prefer APFS clones. On other filesystems copy without replacing a file."""
    try:
        clone(src, dst)
    except OSError as exc:
        if exc.errno not in (errno.ENOTSUP, errno.EXDEV, errno.ENOSYS):
            raise
        with src.open("rb") as reader, dst.open("xb") as writer:
            shutil.copyfileobj(reader, writer, 1024 * 1024)
