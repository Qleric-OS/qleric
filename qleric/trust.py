"""Fail-closed local path trust policy for ``qleric mcp``.

Access is granted strictly by the human operator or MCP host (via ``--root``,
``QLERIC_ALLOWED_ROOTS``, or MCP ``roots/list``) — never by the model. Every
path argument (``paths``, ``compare_paths``, file-backed ``state``) is
validated BEFORE ``open()`` against:
  1. ``realpath()`` + ``commonpath()`` root confinement (blocks ``../`` & symlink escapes),
  2. Dotfile / hidden-segment blocking (blocks ``.env``, ``.ssh``, ``.git``, etc.),
  3. Strict extension allowlist (filings vs. state JSON),
  4. Regular-file check + file size & file count ceilings.
"""
from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from typing import Any, Sequence
from urllib.parse import unquote, urlparse

FILING_EXTENSIONS = frozenset({".htm", ".html", ".xhtml", ".pdf", ".docx", ".txt"})
STATE_EXTENSIONS = frozenset({".json"})
DEFAULT_MAX_FILE_MB = 50.0
DEFAULT_MAX_FILES = 16
PATH_DENIED_CODE = -32001


class PathAccessError(PermissionError):
    """Structured fail-closed path error (zero file content leaked)."""

    code: int = PATH_DENIED_CODE

    def __init__(
        self,
        reason: str,
        path: str,
        message: str,
        *,
        allowed_roots: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.reason = reason
        self.path = path
        self.allowed_roots = list(allowed_roots)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": False,
            "error_code": "PATH_DENIED",
            "reason": self.reason,
            "path": self.path,
            "message": str(self),
            "allowed_roots": list(self.allowed_roots),
            "hint": (
                "Ensure the file is a supported filing (.htm/.html/.xhtml/.pdf/.docx/.txt) "
                "inside an allowed root directory (configure via --root, QLERIC_ALLOWED_ROOTS, "
                "or MCP roots/list)."
            ),
        }


def parse_root_uri(uri: str) -> str | None:
    """Convert an MCP ``file://`` root URI into a normalized realpath, or None."""
    if not isinstance(uri, str) or not uri.strip():
        return None
    raw = uri.strip()
    if raw.startswith("file://"):
        parsed = urlparse(raw)
        if parsed.scheme != "file":
            return None
        path = unquote(parsed.path or "")
        if parsed.netloc and parsed.netloc not in ("", "localhost"):
            path = f"//{parsed.netloc}{path}"
        return os.path.realpath(path) if path else None
    if "://" in raw:
        return None
    return os.path.realpath(os.path.expanduser(raw))


def _norm_roots(roots: Sequence[str]) -> tuple[str, ...]:
    out: list[str] = []
    seen: set[str] = set()
    for r in roots:
        if not r or not str(r).strip():
            continue
        rp = parse_root_uri(str(r)) or os.path.realpath(os.path.expanduser(str(r).strip()))
        if rp not in seen:
            seen.add(rp)
            out.append(rp)
    return tuple(out)


def _has_dot_segment(path: str, matched_root: str | None) -> bool:
    """Reject hidden filenames or hidden path components inside the root."""
    base = os.path.basename(path)
    if base.startswith("."):
        return True
    rel = os.path.relpath(path, matched_root) if matched_root else path
    for part in rel.replace("\\", "/").split("/"):
        if part in ("", ".", ".."):
            continue
        if part.startswith("."):
            return True
    return False


@dataclass(frozen=True)
class PathPolicy:
    """Immutable path trust policy checked before every file open."""

    allowed_roots: tuple[str, ...]
    allow_any_path: bool = False
    max_file_bytes: int = int(DEFAULT_MAX_FILE_MB * 1024 * 1024)
    max_files: int = DEFAULT_MAX_FILES
    explicit_roots: bool = False

    @classmethod
    def from_env(
        cls,
        *,
        roots: Sequence[str] | None = None,
        allow_any_path: bool = False,
        max_file_mb: float = DEFAULT_MAX_FILE_MB,
        max_files: int = DEFAULT_MAX_FILES,
    ) -> "PathPolicy":
        env_raw = os.environ.get("QLERIC_ALLOWED_ROOTS", "").strip()
        env_roots = [r for r in env_raw.split(os.pathsep) if r.strip()] if env_raw else []
        combined = list(roots or ()) + env_roots
        explicit = bool(combined)
        if not combined and not allow_any_path:
            combined = [os.getcwd()]
        return cls(
            allowed_roots=_norm_roots(combined),
            allow_any_path=bool(allow_any_path),
            max_file_bytes=max(1024, int(float(max_file_mb) * 1024 * 1024)),
            max_files=max(1, int(max_files)),
            explicit_roots=explicit,
        )

    @classmethod
    def permissive(
        cls,
        *,
        max_file_mb: float = DEFAULT_MAX_FILE_MB,
        max_files: int = DEFAULT_MAX_FILES,
    ) -> "PathPolicy":
        """Direct-Python fallback when ``mcp.call()`` is invoked without a server policy."""
        return cls(
            allowed_roots=(),
            allow_any_path=True,
            max_file_bytes=max(1024, int(float(max_file_mb) * 1024 * 1024)),
            max_files=max(1, int(max_files)),
            explicit_roots=False,
        )

    def with_mcp_roots(self, uris: Sequence[str]) -> "PathPolicy":
        """Update allowed roots from MCP ``roots/list`` response."""
        parsed = [rp for u in uris if (rp := parse_root_uri(u))]
        if not parsed:
            return self
        merged = (list(self.allowed_roots) + parsed) if self.explicit_roots else parsed
        return PathPolicy(
            allowed_roots=_norm_roots(merged),
            allow_any_path=self.allow_any_path,
            max_file_bytes=self.max_file_bytes,
            max_files=self.max_files,
            explicit_roots=self.explicit_roots,
        )

    def _match_root(self, realpath: str) -> str | None:
        for root in self.allowed_roots:
            try:
                if os.path.commonpath([root, realpath]) == root:
                    return root
            except ValueError:
                continue
        return None

    def check_file(self, path: str, *, kind: str = "filing") -> str:
        """Validate ``path`` before ``open()`` and return its canonical realpath."""
        if not isinstance(path, str) or not path.strip() or "\x00" in path:
            raise PathAccessError(
                "INVALID_PATH", str(path), "path must be a non-empty string without NUL bytes",
                allowed_roots=self.allowed_roots,
            )
        raw = path.strip()
        if os.path.basename(raw).startswith("."):
            raise PathAccessError(
                "DOTFILE_BLOCKED", raw, f"access denied: hidden/dotfile path blocked ({raw})",
                allowed_roots=self.allowed_roots,
            )
        rp = os.path.realpath(os.path.expanduser(raw))
        matched_root: str | None = None
        if not self.allow_any_path:
            matched_root = self._match_root(rp)
            if matched_root is None:
                raise PathAccessError(
                    "OUTSIDE_ALLOWED_ROOTS", raw,
                    f"access denied: '{raw}' resolves outside allowed roots",
                    allowed_roots=self.allowed_roots,
                )
        if _has_dot_segment(rp, matched_root):
            raise PathAccessError(
                "DOTFILE_BLOCKED", raw,
                f"access denied: hidden/dotfile segment blocked ({raw})",
                allowed_roots=self.allowed_roots,
            )
        allowed_exts = STATE_EXTENSIONS if kind == "state" else FILING_EXTENSIONS
        ext = os.path.splitext(rp)[1].lower()
        if ext not in allowed_exts:
            raise PathAccessError(
                "EXTENSION_BLOCKED", raw,
                f"access denied: extension '{ext or '(none)'}' not allowed for {kind}",
                allowed_roots=self.allowed_roots,
            )
        try:
            st = os.stat(rp)
        except OSError as e:
            raise PathAccessError(
                "NOT_FOUND", raw, f"file not readable: {raw} ({e.strerror or e})",
                allowed_roots=self.allowed_roots,
            ) from e
        if not stat.S_ISREG(st.st_mode):
            raise PathAccessError(
                "NOT_A_FILE", raw, f"access denied: '{raw}' is not a regular file",
                allowed_roots=self.allowed_roots,
            )
        if st.st_size > self.max_file_bytes:
            mb = self.max_file_bytes / (1024 * 1024)
            raise PathAccessError(
                "FILE_TOO_LARGE", raw,
                f"access denied: '{raw}' ({st.st_size} bytes) exceeds {mb:.1f} MB limit",
                allowed_roots=self.allowed_roots,
            )
        return rp

    def check_files(self, paths: Sequence[str], *, kind: str = "filing") -> list[str]:
        """Validate a batch of paths against count cap and per-file guards."""
        items = list(paths or ())
        if len(items) > self.max_files:
            raise PathAccessError(
                "TOO_MANY_FILES", f"<{len(items)} files>",
                f"too many files ({len(items)} > max {self.max_files})",
                allowed_roots=self.allowed_roots,
            )
        return [self.check_file(p, kind=kind) for p in items]
