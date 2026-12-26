"""Shared utilities for configuration, path mapping, logging, subprocess execution, and history tracking."""

from __future__ import annotations

import gc
import json
import logging
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any
from urllib.parse import quote

_WINDOWS_DRIVE_RE = re.compile(r"^([A-Za-z]):[\\/](.*)$")
_WSL_MOUNT_RE = re.compile(r"^/mnt/([A-Za-z])/(.*)$")


class SubprocessError(RuntimeError):
    """Raised when an external binary (ffmpeg/ffprobe) fails or is unavailable."""

    def __init__(self, message: str, cmd: list[str], returncode: int | None = None, stderr: str = "") -> None:
        super().__init__(message)
        self.cmd = cmd
        self.returncode = returncode
        self.stderr = stderr


def is_wsl2() -> bool:
    """Return True when running inside Windows Subsystem for Linux."""
    if os.name != "posix":
        return False
    if os.environ.get("WSL_DISTRO_NAME"):
        return True
    proc_version = Path("/proc/version")
    if proc_version.exists():
        try:
            return "microsoft" in proc_version.read_text(encoding="utf-8", errors="ignore").lower()
        except OSError:
            return False
    return False


def windows_to_wsl_path(path_str: str) -> str:
    """Convert a Windows path (e.g. D:\\Streams\\file) to /mnt/d/Streams/file."""
    match = _WINDOWS_DRIVE_RE.match(path_str.strip())
    if not match:
        return path_str
    drive = match.group(1).lower()
    rest = match.group(2).replace("\\", "/")
    return f"/mnt/{drive}/{rest}"


def wsl_to_windows_path(path_str: str) -> str:
    """Convert a /mnt/<drive>/... WSL path to a forward-slash Windows path (<DRIVE>:/...)."""
    normalized = path_str.replace("\\", "/")
    match = _WSL_MOUNT_RE.match(normalized)
    if match:
        drive = match.group(1).upper()
        rest = match.group(2)
        return f"{drive}:/{rest}"
    win_match = _WINDOWS_DRIVE_RE.match(path_str.strip())
    if win_match:
        drive = win_match.group(1).upper()
        rest = win_match.group(2).replace("\\", "/")
        return f"{drive}:/{rest}"
    return normalized


def to_windows_file_uri(path: str | Path) -> str:
    """Format a path as a DaVinci Resolve compatible file:/// URI."""
    win_path = wsl_to_windows_path(str(path))
    win_match = _WINDOWS_DRIVE_RE.match(win_path)
    if win_match:
        drive = win_match.group(1).upper()
        rest = quote(win_match.group(2).replace("\\", "/"), safe="/-_.~")
        return f"file:///{drive}:/{rest}"
    posix_abs = str(Path(path).resolve()).replace("\\", "/")
    if not posix_abs.startswith("/"):
        posix_abs = "/" + posix_abs
    return "file://" + quote(posix_abs, safe="/-_.~")


def detect_default_videos_dir() -> Path:
    """Detect the default Windows or WSL2 user Videos directory."""
    env_override = os.environ.get("STREAM_VIDEOS_DIR", "").strip()
    if env_override:
        return resolve_runtime_path(env_override, Path.cwd())

    if is_wsl2():
        # Prefer the active Windows user profile mounted under /mnt/c/Users
        win_user = os.environ.get("USERNAME") or os.environ.get("USER")
        if win_user:
            candidate = Path(f"/mnt/c/Users/{win_user}/Videos")
            if candidate.exists():
                return candidate
        users_root = Path("/mnt/c/Users")
        if users_root.exists():
            skip = {"Public", "Default", "Default User", "All Users"}
            for entry in sorted(users_root.iterdir()):
                if entry.is_dir() and entry.name not in skip:
                    vid = entry / "Videos"
                    if vid.exists():
                        return vid
    return Path.home() / "Videos"


def resolve_runtime_path(raw_path: str | Path, base_dir: Path) -> Path:
    """Resolve config paths cleanly across Windows, WSL2, relative paths, and 'auto'."""
    text = str(raw_path).strip()
    if text.lower() == "auto":
        return detect_default_videos_dir()

    text = os.path.expandvars(text)
    if is_wsl2() and _WINDOWS_DRIVE_RE.match(text):
        text = windows_to_wsl_path(text)

    candidate = Path(text).expanduser()
    if not candidate.is_absolute():
        candidate = (base_dir / candidate).resolve()
    return candidate


def load_dotenv_if_present(env_path: Path) -> None:
    """Load key=value pairs from a .env file without overriding existing environment variables."""
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv(dotenv_path=env_path, override=False)
        return
    except ImportError:
        pass

    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def resolve_binary_path(binary_name: str) -> str:
    """Resolve an executable name (like ffmpeg/ffprobe), checking WinGet paths on Windows if needed."""
    text = str(binary_name).strip()
    if not text:
        return text
    found = shutil.which(text)
    if found:
        return found
    if os.name == "nt" and Path(text).name in {"ffmpeg", "ffmpeg.exe", "ffprobe", "ffprobe.exe"}:
        exe_name = text if text.lower().endswith(".exe") else f"{text}.exe"
        local_app = Path(os.environ.get("LOCALAPPDATA", ""))
        if local_app.exists():
            winget_link = local_app / "Microsoft" / "WinGet" / "Links" / exe_name
            if winget_link.exists():
                return str(winget_link)
            pkg_root = local_app / "Microsoft" / "WinGet" / "Packages"
            if pkg_root.exists():
                for match in sorted(pkg_root.glob(f"Gyan.FFmpeg*/**/bin/{exe_name}"), reverse=True):
                    if match.is_file():
                        return str(match)
    return text


def load_config(config_path: str | Path) -> dict[str, Any]:
    """Load YAML or JSON configuration, apply environment overrides, and resolve paths."""
    cfg_file = Path(config_path).resolve()
    base_dir = cfg_file.parent
    load_dotenv_if_present(base_dir / ".env")

    if not cfg_file.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_file}")

    raw_text = cfg_file.read_text(encoding="utf-8")
    if cfg_file.suffix.lower() == ".json":
        config: dict[str, Any] = json.loads(raw_text)
    else:
        try:
            import yaml  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "PyYAML is required to read config.yaml. Run `pip install -r requirements.txt`."
            ) from exc
        loaded = yaml.safe_load(raw_text)
        if not isinstance(loaded, dict):
            raise ValueError(f"Invalid configuration structure in {cfg_file}")
        config = loaded

    config["_base_dir"] = str(base_dir)
    config["_config_path"] = str(cfg_file)

    paths_cfg = config.setdefault("paths", {})
    raw_videos_override = os.environ.get("STREAM_VIDEOS_DIR", "").strip()
    if raw_videos_override:
        paths_cfg["raw_videos_dir"] = raw_videos_override

    resolved_paths: dict[str, Path] = {}
    for key in (
        "raw_videos_dir",
        "workspace_dir",
        "resolve_imports_dir",
        "output_shorts_dir",
        "history_file",
        "log_dir",
        "fonts_dir",
        "bgm_dir",
        "sfx_dir",
        "system_prompt_file",
    ):
        val = paths_cfg.get(key)
        if val:
            resolved_paths[key] = resolve_runtime_path(val, base_dir)
    for bin_key in ("ffmpeg_bin", "ffprobe_bin"):
        if paths_cfg.get(bin_key):
            paths_cfg[bin_key] = resolve_binary_path(str(paths_cfg[bin_key]))
    config["resolved_paths"] = resolved_paths

    # Environment variable overrides for secrets & Ollama
    telegram_cfg = config.setdefault("telegram", {})
    if os.environ.get("TELEGRAM_BOT_TOKEN"):
        telegram_cfg["bot_token"] = os.environ["TELEGRAM_BOT_TOKEN"].strip()
    if os.environ.get("TELEGRAM_CHAT_ID"):
        telegram_cfg["chat_id"] = os.environ["TELEGRAM_CHAT_ID"].strip()

    ollama_cfg = config.setdefault("ollama", {})
    if os.environ.get("OLLAMA_BASE_URL"):
        ollama_cfg["base_url"] = os.environ["OLLAMA_BASE_URL"].strip()
    if os.environ.get("OLLAMA_CONTEXT_LENGTH"):
        try:
            ollama_cfg["context_length"] = int(os.environ["OLLAMA_CONTEXT_LENGTH"])
        except ValueError:
            pass

    deepseek_cfg = config.setdefault("deepseek", {})
    if os.environ.get("DEEPSEEK_API_KEY"):
        deepseek_cfg["api_key"] = os.environ["DEEPSEEK_API_KEY"].strip()
    if os.environ.get("DEEPSEEK_BASE_URL"):
        deepseek_cfg["base_url"] = os.environ["DEEPSEEK_BASE_URL"].strip()
    if os.environ.get("DEEPSEEK_MODEL"):
        deepseek_cfg["model"] = os.environ["DEEPSEEK_MODEL"].strip()

    return config


def setup_logger(name: str, log_dir: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Create a UTF-8 safe logger writing to stdout and a rotating log file."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False

    target_log_file = str((log_dir / "pipeline.log").resolve()) if log_dir is not None else None
    if logger.handlers:
        existing_files = [
            getattr(h, "baseFilename", None)
            for h in logger.handlers
            if isinstance(h, RotatingFileHandler)
        ]
        if existing_files == ([target_log_file] if target_log_file else []):
            return logger
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Reconfigure stdout on Windows consoles to avoid UnicodeEncodeError with Thai text
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except OSError:
            pass

    if sys.stdout is not None:
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(level)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_dir / "pipeline.log",
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def run_command(
    cmd: list[str],
    cwd: Path | None = None,
    timeout: int | None = None,
    logger: logging.Logger | None = None,
) -> subprocess.CompletedProcess[str]:
    """Execute an external command and raise SubprocessError on failure."""
    if logger:
        logger.debug("Running command: %s", " ".join(cmd))

    try:
        result = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else None,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError as exc:
        raise SubprocessError(
            f"Required executable not found: {cmd[0]}. Please install it and add it to PATH.",
            cmd=cmd,
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise SubprocessError(
            f"Command timed out after {timeout}s: {' '.join(cmd)}",
            cmd=cmd,
            stderr=str(exc.stderr or ""),
        ) from exc

    if result.returncode != 0:
        stderr_tail = (result.stderr or "").strip()[-1500:]
        raise SubprocessError(
            f"Command failed (exit {result.returncode}): {cmd[0]}\n{stderr_tail}",
            cmd=cmd,
            returncode=result.returncode,
            stderr=result.stderr or "",
        )
    return result


def load_history(history_path: Path) -> dict[str, Any]:
    """Load processed_history.json safely, returning an initialized dict if absent."""
    if not history_path.exists():
        return {"processed_files": {}}
    try:
        data = json.loads(history_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("processed_files"), dict):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"processed_files": {}}


def save_history(history_path: Path, history: dict[str, Any]) -> None:
    """Persist processed_history.json atomically."""
    history_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = history_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, history_path)


def _history_key(video_path: Path) -> str:
    return wsl_to_windows_path(str(video_path.resolve())).lower()


def is_video_processed(history: dict[str, Any], video_path: Path) -> bool:
    """Check whether a video file has already completed processing."""
    processed = history.get("processed_files", {})
    key = _history_key(video_path)
    entry = processed.get(key)
    if not isinstance(entry, dict):
        return False
    if entry.get("status") != "completed":
        return False
    try:
        stat = video_path.stat()
        recorded_size = entry.get("file_size_bytes")
        if recorded_size is not None and int(recorded_size) != int(stat.st_size):
            return False
    except OSError:
        pass
    return True


def record_processed_video(
    history_path: Path,
    video_path: Path,
    run_id: str,
    clips_generated: int,
    outputs: list[str],
) -> None:
    """Record a completed stream file in processed_history.json."""
    history = load_history(history_path)
    stat = video_path.stat()
    key = _history_key(video_path)
    history.setdefault("processed_files", {})[key] = {
        "filename": video_path.name,
        "resolved_path": str(video_path.resolve()),
        "windows_path": wsl_to_windows_path(str(video_path.resolve())),
        "file_size_bytes": stat.st_size,
        "file_mtime": stat.st_mtime,
        "processed_at": datetime.now(timezone.utc).isoformat(),
        "run_id": run_id,
        "clips_generated": clips_generated,
        "outputs": outputs,
        "status": "completed",
    }
    save_history(history_path, history)


def release_cuda_memory(logger: logging.Logger | None = None) -> None:
    """Explicitly run garbage collection and release PyTorch CUDA cached VRAM."""
    gc.collect()
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
            if logger:
                logger.info("Released CUDA VRAM cache via gc.collect() + torch.cuda.empty_cache().")
            return
    except ImportError:
        pass

    if logger:
        logger.info("Garbage collection completed (torch CUDA unavailable or not loaded).")


def clamp(value: float, low: float, high: float) -> float:
    """Clamp value into [low, high]."""
    return max(low, min(high, value))


def format_hms(seconds: float) -> str:
    """Format seconds as HH:MM:SS.mmm."""
    total_ms = max(0, int(round(seconds * 1000)))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"
