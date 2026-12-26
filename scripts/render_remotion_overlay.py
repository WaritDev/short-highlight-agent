"""Python CLI and importable bridge for rendering transparent Remotion esports overlays.

Invokes the self-contained Remotion 4 project under ``./remotion`` to produce a
1080x1920 @ 60fps alpha-channel overlay (ProRes 4444 ``.mov`` or VP9 ``.webm``)
for compositing in ``step4_preview_render.py``. Degrades gracefully to ``None``
when Node/npx or ``remotion/node_modules`` is unavailable and
``fallback_to_ffmpeg`` is enabled.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_REMOTION_CFG: dict[str, Any] = {
    "enabled": True,
    "project_dir": "./remotion",
    "entry": "src/index.ts",
    "composition_id": "EsportsGlitchOverlay",
    "fps": 60,
    "codec": "prores",
    "prores_profile": "4444",
    "theme": "prx",
    "timeout_seconds": 180,
    "fallback_to_ffmpeg": True,
}

# Semantic hype classification matching step3_resolve_exporter.py
_HYPE_DANGER_RE = re.compile(
    r"(?:^|\b)(?:dead|fail|rip|low|one\s*shot|headshot|cracked)(?:\b|$)|"
    r"(?:ตาย|แตก|โดน|เจ็บ|โลว์|วืด|บีม|เหี้ย|บ้า|เฟล|ไม่โดน|อยู่ไม่ได้)",
    re.IGNORECASE,
)
_HYPE_PLAY_RE = re.compile(
    r"(?:^|\b)(?:ace|clutch|flawless|bait|flank|cover|push|peek|site|mid|heaven|hell|ct|"
    r"spike|plant|defuse|ulti|smoke|flash|stun|molly|vandal|phantom|operator|valorant|tiktok|"
    r"gg|nice|1v\d|\d+)(?:\b|$)|"
    r"(?:คลัทช์|อัลติ|สตั๊น|สโมค|ฟลอว์เลส|คัฟเวอร์|แฟล้งค์|สวย|ตึง|เก็บ|เคลียร์|บอม)",
    re.IGNORECASE,
)


def classify_word_hype(word_text: str) -> str:
    """Classify a Thai/English token into Remotion caption hype roles: normal | danger | play."""
    text = str(word_text or "").strip()
    if not text:
        return "normal"
    if _HYPE_DANGER_RE.search(text):
        return "danger"
    if _HYPE_PLAY_RE.search(text):
        return "play"
    return "normal"


def _normalize_theme(raw_theme: Any) -> str:
    val = str(raw_theme or "prx").strip().lower()
    if val in {"fullsense", "full_sense", "fs"}:
        return "fullsense"
    return "prx"


def _normalize_markers(raw_markers: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for mk in raw_markers or []:
        if not isinstance(mk, dict):
            continue
        raw_time = mk.get("time")
        if raw_time is None:
            raw_time = mk.get("timeline_time")
        if raw_time is None:
            raw_time = mk.get("timestamp", 0.0)
        try:
            t = max(0.0, round(float(raw_time), 4))
        except (TypeError, ValueError):
            continue

        label = str(mk.get("label") or mk.get("type") or "").strip()
        if not label:
            continue
        if not (label.startswith("[") and label.endswith("]")):
            label = f"[{label.upper()}]"

        entry: dict[str, Any] = {"time": t, "label": label}
        note = str(mk.get("note") or "").strip()
        if note:
            entry["note"] = note
        normalized.append(entry)

    normalized.sort(key=lambda item: float(item["time"]))
    return normalized


def _normalize_captions(raw_captions: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for cue in raw_captions or []:
        if not isinstance(cue, dict):
            continue
        text = str(cue.get("text") or "").strip()
        try:
            start = max(0.0, round(float(cue.get("start", 0.0)), 4))
            end = max(start + 0.05, round(float(cue.get("end", start + 0.5)), 4))
        except (TypeError, ValueError):
            continue

        words_out: list[dict[str, Any]] = []
        raw_words = cue.get("words")
        if isinstance(raw_words, list):
            for w in raw_words:
                if not isinstance(w, dict):
                    continue
                word_str = str(w.get("word") if w.get("word") is not None else w.get("text") or "").strip()
                if not word_str:
                    continue
                try:
                    w_start = max(0.0, round(float(w.get("start", start)), 4))
                    w_end = max(w_start + 0.02, round(float(w.get("end", end)), 4))
                except (TypeError, ValueError):
                    continue
                raw_hype = str(w.get("hype") or "").strip().lower()
                hype = raw_hype if raw_hype in {"normal", "danger", "play"} else classify_word_hype(word_str)
                words_out.append(
                    {
                        "word": word_str,
                        "start": w_start,
                        "end": w_end,
                        "hype": hype,
                    }
                )

        if not text and words_out:
            text = " ".join(w["word"] for w in words_out)
        if not text:
            continue

        cue_entry: dict[str, Any] = {
            "start": start,
            "end": end,
            "text": text,
        }
        if words_out:
            cue_entry["words"] = words_out
        normalized.append(cue_entry)

    normalized.sort(key=lambda item: float(item["start"]))
    return normalized


def build_remotion_props(
    package: dict[str, Any],
    render_cfg: dict[str, Any],
    render_captions: bool = False,
    captions: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build a strict-schema Remotion props dict matching ``remotion/src/types.ts``."""
    pkg = package or {}
    rcfg = render_cfg or {}
    remotion_cfg = rcfg.get("remotion") if isinstance(rcfg.get("remotion"), dict) else {}
    vfx_cfg = rcfg.get("vfx") if isinstance(rcfg.get("vfx"), dict) else {}

    timeline_plan = pkg.get("timeline_plan") if isinstance(pkg.get("timeline_plan"), dict) else {}
    clip = pkg.get("clip") if isinstance(pkg.get("clip"), dict) else {}
    obs_layout = pkg.get("obs_layout") if isinstance(pkg.get("obs_layout"), dict) else {}

    width = int(pkg.get("width") or timeline_plan.get("width") or rcfg.get("width") or 1080)
    height = int(pkg.get("height") or timeline_plan.get("height") or rcfg.get("height") or 1920)
    fps = max(
        1,
        int(
            remotion_cfg.get("fps")
            or timeline_plan.get("fps")
            or pkg.get("fps")
            or rcfg.get("fps")
            or DEFAULT_REMOTION_CFG["fps"]
        ),
    )

    markers_src = (
        pkg.get("markers")
        if isinstance(pkg.get("markers"), list)
        else timeline_plan.get("timeline_markers")
    )
    markers = _normalize_markers(markers_src)

    if captions is not None:
        normalized_captions = _normalize_captions(captions)
    elif render_captions:
        sub_src = (
            pkg.get("captions")
            if isinstance(pkg.get("captions"), list)
            else timeline_plan.get("subtitles")
        )
        normalized_captions = _normalize_captions(sub_src)
    else:
        normalized_captions = []

    raw_duration = timeline_plan.get("total_duration")
    if raw_duration is None:
        raw_duration = pkg.get("total_duration")
    if raw_duration is not None:
        try:
            total_duration = max(0.0, float(raw_duration))
        except (TypeError, ValueError):
            total_duration = 0.0
    else:
        max_cap_end = max((float(c["end"]) for c in normalized_captions), default=0.0)
        max_mk_end = max((float(m["time"]) + 1.0 for m in markers), default=0.0)
        total_duration = max(max_cap_end, max_mk_end, 3.0)

    if pkg.get("durationInFrames") is not None and raw_duration is None:
        duration_in_frames = max(1, int(round(float(pkg["durationInFrames"]))))
    else:
        duration_in_frames = max(1, int(round(total_duration * fps)))

    hook_options = clip.get("hook_options") if isinstance(clip.get("hook_options"), list) else []
    hook_title = str(
        pkg.get("hookTitle")
        if pkg.get("hookTitle") is not None
        else (
            timeline_plan.get("hook_title")
            or pkg.get("hook_title")
            or (hook_options[0] if hook_options else "")
        )
    ).strip()

    category = str(
        pkg.get("category")
        or clip.get("category")
        or "intense_clutch"
    ).strip()

    theme = _normalize_theme(
        pkg.get("theme")
        or remotion_cfg.get("theme")
        or vfx_cfg.get("theme")
        or DEFAULT_REMOTION_CFG["theme"]
    )

    split_top_height = int(
        pkg.get("splitTopHeight")
        or obs_layout.get("split_top_height")
        or pkg.get("split_top_height")
        or 1260
    )

    layout_mode = str(obs_layout.get("mode", "split_webcam")).strip().lower()
    if "showNeonDivider" in pkg and pkg["showNeonDivider"] is not None:
        show_neon_divider = bool(pkg["showNeonDivider"])
    elif "show_neon_divider" in remotion_cfg and remotion_cfg["show_neon_divider"] is not None:
        show_neon_divider = bool(remotion_cfg["show_neon_divider"])
    else:
        neon_enabled = bool(vfx_cfg.get("neon_divider_enabled", True))
        show_neon_divider = neon_enabled and layout_mode == "split_webcam"

    return {
        "width": width,
        "height": height,
        "fps": fps,
        "durationInFrames": duration_in_frames,
        "hookTitle": hook_title,
        "category": category,
        "theme": theme,
        "splitTopHeight": split_top_height,
        "showNeonDivider": show_neon_divider,
        "renderCaptions": bool(render_captions),
        "markers": markers,
        "captions": normalized_captions,
    }


def _resolve_project_dir(raw_project_dir: str | Path) -> Path:
    candidate = Path(raw_project_dir)
    if candidate.is_absolute():
        return candidate.resolve()
    if candidate.exists():
        return candidate.resolve()
    repo_candidate = (PROJECT_ROOT / candidate).resolve()
    if repo_candidate.exists():
        return repo_candidate
    return candidate.resolve()


def _find_npx_binary(configured_bin: str = "npx") -> str | None:
    found = shutil.which(configured_bin)
    if found:
        return found
    if configured_bin == "npx":
        return shutil.which("npx.cmd")
    return None


def _build_render_command(
    npx_executable: str,
    entry: str,
    composition_id: str,
    output_path: Path,
    props_json_path: Path,
    codec: str,
    prores_profile: str = "4444",
    concurrency: int | None = None,
    gl_renderer: str | None = None,
) -> list[str]:
    cmd: list[str] = [
        npx_executable,
        "remotion",
        "render",
        entry,
        composition_id,
        str(output_path),
        f"--props={props_json_path}",
    ]
    if codec == "vp9":
        cmd.extend(
            [
                "--codec=vp9",
                "--image-format=png",
                "--pixel-format=yuva420p",
            ]
        )
    else:
        cmd.extend(
            [
                "--codec=prores",
                f"--prores-profile={prores_profile}",
                "--image-format=png",
                "--pixel-format=yuva444p10le",
            ]
        )

    if concurrency is not None and int(concurrency) > 0:
        cmd.append(f"--concurrency={int(concurrency)}")
    if gl_renderer:
        cmd.append(f"--gl={gl_renderer}")
    return cmd


def render_overlay_mov(
    props_json_path: Path,
    output_path: Path,
    remotion_cfg: dict[str, Any] | None = None,
    logger: logging.Logger | None = None,
) -> Path | None:
    """Render a transparent alpha Remotion overlay (.mov ProRes 4444 or .webm VP9).

    Returns the rendered overlay ``Path`` on success, or ``None`` if Remotion is
    disabled or unavailable and ``fallback_to_ffmpeg`` is True (default).
    """
    cfg = dict(DEFAULT_REMOTION_CFG)
    if isinstance(remotion_cfg, dict):
        for k, v in remotion_cfg.items():
            if v is not None:
                cfg[k] = v

    fallback = bool(cfg.get("fallback_to_ffmpeg", True))

    if not bool(cfg.get("enabled", True)):
        if logger:
            logger.info("Remotion overlay disabled via config; skipping render.")
        return None

    props_path = Path(props_json_path).resolve()
    if not props_path.is_file():
        msg = f"Remotion props JSON not found: {props_path}"
        if fallback:
            if logger:
                logger.warning("%s (falling back to FFmpeg VFX).", msg)
            return None
        raise FileNotFoundError(msg)

    project_dir = _resolve_project_dir(cfg.get("project_dir", "./remotion"))
    node_modules_dir = project_dir / "node_modules"
    if not project_dir.is_dir() or not node_modules_dir.is_dir():
        msg = (
            f"Remotion project or node_modules missing at {project_dir}. "
            "Run `cd remotion && npm install` on this machine to enable Remotion overlays."
        )
        if fallback:
            if logger:
                logger.warning("%s Falling back to pure-FFmpeg VFX.", msg)
            return None
        raise FileNotFoundError(msg)

    npx_bin_name = str(cfg.get("npx_bin", "npx") or "npx")
    npx_exec = _find_npx_binary(npx_bin_name)
    if not npx_exec:
        msg = (
            f"Node.js / `{npx_bin_name}` executable not found on PATH. "
            "Install Node.js 20+ LTS to enable Remotion overlays."
        )
        if fallback:
            if logger:
                logger.warning("%s Falling back to pure-FFmpeg VFX.", msg)
            return None
        raise FileNotFoundError(msg)

    codec = str(cfg.get("codec", "prores") or "prores").strip().lower()
    if codec not in {"prores", "vp9"}:
        if logger:
            logger.warning("Unsupported Remotion codec '%s'; defaulting to 'prores'.", codec)
        codec = "prores"

    out_path = Path(output_path).resolve()
    if codec == "vp9" and out_path.suffix.lower() != ".webm":
        out_path = out_path.with_suffix(".webm")
    elif codec == "prores" and out_path.suffix.lower() not in {".mov", ".mkv"}:
        out_path = out_path.with_suffix(".mov")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    entry = str(cfg.get("entry", "src/index.ts") or "src/index.ts")
    composition_id = str(cfg.get("composition_id", "EsportsGlitchOverlay") or "EsportsGlitchOverlay")
    prores_profile = str(cfg.get("prores_profile", "4444") or "4444")
    timeout_seconds = max(10, int(cfg.get("timeout_seconds", 180)))

    cmd = _build_render_command(
        npx_executable=npx_exec,
        entry=entry,
        composition_id=composition_id,
        output_path=out_path,
        props_json_path=props_path,
        codec=codec,
        prores_profile=prores_profile,
        concurrency=cfg.get("concurrency"),
        gl_renderer=cfg.get("gl"),
    )

    if logger:
        logger.info("Rendering Remotion overlay (%s, codec=%s) -> %s", composition_id, codec, out_path)

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(project_dir),
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        msg = f"Remotion render timed out after {timeout_seconds}s for {out_path.name}"
        if fallback:
            if logger:
                logger.warning("%s; falling back to pure-FFmpeg VFX.", msg)
            return None
        raise RuntimeError(msg) from exc
    except OSError as exc:
        msg = f"Failed to execute Remotion CLI ({npx_exec}): {exc}"
        if fallback:
            if logger:
                logger.warning("%s; falling back to pure-FFmpeg VFX.", msg)
            return None
        raise RuntimeError(msg) from exc

    if proc.returncode != 0:
        err_tail = (proc.stderr or proc.stdout or "").strip()[-800:]
        msg = f"Remotion render failed (exit {proc.returncode}): {err_tail}"
        if fallback:
            if logger:
                logger.warning("%s — falling back to pure-FFmpeg VFX.", msg)
            return None
        raise RuntimeError(msg)

    if logger:
        logger.info("Remotion overlay rendered successfully: %s", out_path)
    return out_path


def _setup_cli_logger() -> logging.Logger:
    logger = logging.getLogger("render_remotion_overlay")
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("[%(levelname)s] %(message)s"))
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build Remotion props JSON and/or render a transparent alpha esports overlay."
    )
    parser.add_argument("--props", type=Path, help="Path to Remotion props JSON file.")
    parser.add_argument("--output", type=Path, help="Output path (.mov for prores, .webm for vp9).")
    parser.add_argument("--package", type=Path, help="Optional clip_package.json to build props from.")
    parser.add_argument("--config", type=Path, help="Optional config.yaml to read render.* settings.")
    parser.add_argument("--write-props", type=Path, help="Write generated props JSON to this path.")
    parser.add_argument("--render-captions", action="store_true", help="Include kinetic captions in built props.")
    parser.add_argument("--project-dir", default="./remotion", help="Path to Remotion project directory.")
    parser.add_argument("--composition", default="EsportsGlitchOverlay", help="Remotion composition ID.")
    parser.add_argument("--codec", choices=["prores", "vp9"], default="prores", help="Transparent alpha codec.")
    parser.add_argument("--timeout", type=int, default=180, help="Render timeout in seconds.")
    parser.add_argument("--strict", action="store_true", help="Raise/fail instead of falling back cleanly.")
    args = parser.parse_args(argv)

    logger = _setup_cli_logger()

    render_cfg: dict[str, Any] = {}
    if args.config and args.config.is_file():
        try:
            import yaml  # type: ignore

            loaded = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
            if isinstance(loaded, dict) and isinstance(loaded.get("render"), dict):
                render_cfg = loaded["render"]
        except Exception as exc:
            logger.warning("Could not parse config %s (%s); using defaults.", args.config, exc)

    props_path = args.props
    if args.package:
        pkg_data = json.loads(args.package.read_text(encoding="utf-8"))
        built_props = build_remotion_props(
            package=pkg_data,
            render_cfg=render_cfg,
            render_captions=args.render_captions,
        )
        target_props = args.write_props or args.props
        if target_props:
            target_props.parent.mkdir(parents=True, exist_ok=True)
            target_props.write_text(json.dumps(built_props, indent=2, ensure_ascii=False), encoding="utf-8")
            props_path = target_props
            logger.info("Wrote Remotion props -> %s", target_props)
        else:
            print(json.dumps(built_props, indent=2, ensure_ascii=False))

    if not args.output:
        return 0

    if not props_path:
        logger.error("--props or --package + --write-props is required when --output is set.")
        return 2

    remotion_cfg = dict(render_cfg.get("remotion") or {})
    remotion_cfg.update(
        {
            "project_dir": args.project_dir,
            "composition_id": args.composition,
            "codec": args.codec,
            "timeout_seconds": args.timeout,
            "fallback_to_ffmpeg": not args.strict,
        }
    )

    result = render_overlay_mov(
        props_json_path=props_path,
        output_path=args.output,
        remotion_cfg=remotion_cfg,
        logger=logger,
    )
    if result is None:
        return 1 if args.strict else 0
    print(str(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
