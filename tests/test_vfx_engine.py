"""Unit tests for the PRX/FULL SENSE FFmpeg VFX engine, Clean Master mode,
Remotion transparent overlay compositing fallback, and fast Phase-2 subtitle burn API.
"""

from __future__ import annotations

import contextlib
import json
import re
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pipeline_utils
import step4_preview_render


def _sample_segments(with_teaser: bool = True) -> list[dict]:
    if with_teaser:
        return [
            {
                "source_start": 40.0,
                "source_end": 41.8,
                "duration": 1.8,
                "timeline_start": 0.0,
                "timeline_end": 1.8,
                "is_teaser": True,
            },
            {
                "source_start": 10.0,
                "source_end": 18.2,
                "duration": 8.2,
                "timeline_start": 1.8,
                "timeline_end": 10.0,
                "is_teaser": False,
            },
        ]
    return [
        {
            "source_start": 10.0,
            "source_end": 20.0,
            "duration": 10.0,
            "timeline_start": 0.0,
            "timeline_end": 10.0,
            "is_teaser": False,
        }
    ]


@contextlib.contextmanager
def _patch_remotion_import(*, return_value=None, side_effect=None):
    """Intercept only `scripts.render_remotion_overlay` imports without breaking stdlib/mock resolution."""
    import importlib as _real_importlib

    real_import = _real_importlib.import_module

    def _scoped_import(name: str, package: str | None = None):
        if name == "scripts.render_remotion_overlay":
            if side_effect is not None:
                raise side_effect
            return return_value
        return real_import(name, package)

    with mock.patch.object(step4_preview_render.importlib, "import_module", side_effect=_scoped_import):
        yield


def _sample_obs_layout(mode: str = "split_webcam") -> dict:
    return {
        "source_width": 1920,
        "source_height": 1080,
        "mode": mode,
        "gameplay_crop": {"x": 260, "y": 0, "w": 1080, "h": 1080},
        "webcam_crop": {"x": 1350, "y": 760, "w": 560, "h": 315},
        "split_top_height": 1260,
        "split_bottom_height": 660,
    }


def _make_package(tmp: Path, with_burn_ass: bool = True) -> tuple[dict, dict, dict]:
    pkg_dir = tmp / "Resolve_Imports" / "2026-12-26_clip_01"
    out_dir = tmp / "Output_Shorts"
    fonts_dir = tmp / "fonts"
    sfx_dir = tmp / "sfx"
    for d in (pkg_dir, out_dir, fonts_dir, sfx_dir):
        d.mkdir(parents=True, exist_ok=True)

    (sfx_dir / "whoosh.wav").write_bytes(b"RIFF")
    (sfx_dir / "boom.wav").write_bytes(b"RIFF")
    (sfx_dir / "glitch.wav").write_bytes(b"RIFF")
    video_path = tmp / "raw_stream.mkv"
    video_path.write_bytes(b"RAWVIDEO")

    burn_ass = pkg_dir / "preview_burn.ass"
    if with_burn_ass:
        burn_ass.write_text("[Script Info]\nPlayResX: 1080\n", encoding="utf-8")

    package = {
        "package_name": "2026-12-26_clip_01",
        "package_dir": str(pkg_dir),
        "fcpxml_path": str(pkg_dir / "2026-12-26_clip_01.fcpxml"),
        "srt_path": str(pkg_dir / "subtitles.srt"),
        "ass_path": str(pkg_dir / "subtitles.ass"),
        "burn_ass_path": str(burn_ass),
        "obs_layout": _sample_obs_layout(),
        "clip": {
            "clip_id": "clip_01",
            "viral_score": 9.1,
            "category": "intense_clutch",
            "scene_type": "clutch_or_kill",
            "hook_options": ["1v3 โคตรตึง!"],
            "caption_and_hashtags": "PRX style clutch #ValorantTH",
        },
        "timeline_plan": {
            "clip_id": "clip_01",
            "fps": 60,
            "total_duration": 10.0,
            "hook_title": "1v3 โคตรตึง!",
            "timeline_segments": _sample_segments(with_teaser=True),
            "timeline_markers": [
                {"timeline_time": 0.0, "label": "[HOOK]", "note": "1v3 โคตรตึง!"},
                {"timeline_time": 3.5, "label": "[GLITCH_HIT]", "note": "ช็อตปาดหัว"},
                {"timeline_time": 5.8, "label": "[IMPACT_SHAKE]", "note": "ปิดเกม"},
                {"timeline_time": 6.4, "label": "[KILL_BANNER]", "note": "1v3 CLUTCH"},
            ],
            "hook_choreography": {"focal_layer": "gameplay", "onset_time": 0.30, "anchor_xy": [0.5, 0.46]},
        },
    }
    media_info = {
        "video_path": str(video_path),
        "mic_audio_order": 1,
        "game_audio_order": 2,
    }
    config = {
        "paths": {"ffmpeg_bin": "ffmpeg"},
        "resolved_paths": {
            "output_shorts_dir": out_dir,
            "fonts_dir": fonts_dir,
            "sfx_dir": sfx_dir,
            "bgm_dir": tmp / "bgm_missing",
        },
        "obs_layout": _sample_obs_layout(),
        "resolve_export": {"width": 1080, "height": 1920, "fps": 60},
        "audio": {"game_mix_volume": 0.85, "game_target_lufs": -20.0},
        "render": {
            "video_codec": "h264_nvenc",
            "nvenc_preset": "p5",
            "nvenc_cq": 26,
            "audio_codec": "aac",
            "audio_bitrate": "192k",
            "audio_sample_rate": 48000,
            "allow_cpu_fallback": True,
            "bgm_enabled": False,
            "sfx_enabled": True,
            "vfx": {
                "profile": "prx_glitch",
                "rgb_glitch_enabled": True,
                "rgb_glitch_shift_px": 10,
                "impact_shake_enabled": True,
                "impact_shake_px": 14,
                "flash_cut_enabled": True,
                "flash_strength": 0.14,
                "speed_ramp_enabled": True,
                "speed_ramp_slow_factor": 0.65,
                "neon_divider_enabled": True,
            },
            "remotion": {
                "enabled": True,
                "project_dir": "./remotion",
                "composition_id": "EsportsGlitchOverlay",
                "fps": 60,
                "codec": "prores",
                "timeout_seconds": 180,
                "fallback_to_ffmpeg": True,
            },
        },
    }
    return package, media_info, config


class TestVfxConfigAndFilters(unittest.TestCase):
    def test_vfx_and_remotion_config_defaults_and_clamping(self) -> None:
        vfx = step4_preview_render.resolve_vfx_config({})
        self.assertEqual(vfx["profile"], "prx_glitch")
        self.assertTrue(vfx["rgb_glitch_enabled"])
        self.assertEqual(vfx["rgb_glitch_shift_px"], 10)
        self.assertTrue(vfx["impact_shake_enabled"])
        self.assertEqual(vfx["impact_shake_px"], 14)
        self.assertTrue(vfx["flash_cut_enabled"])
        self.assertAlmostEqual(vfx["flash_strength"], 0.14)
        self.assertTrue(vfx["speed_ramp_enabled"])
        self.assertAlmostEqual(vfx["speed_ramp_slow_factor"], 0.65)
        self.assertTrue(vfx["neon_divider_enabled"])

        # Standard profile disables VFX by default, while explicit overrides still activate
        std = step4_preview_render.resolve_vfx_config(
            {"vfx": {"profile": "standard", "rgb_glitch_enabled": True, "rgb_glitch_shift_px": 99}}
        )
        self.assertEqual(std["profile"], "standard")
        self.assertTrue(std["rgb_glitch_enabled"])
        self.assertEqual(std["rgb_glitch_shift_px"], 32)  # clamped
        self.assertFalse(std["impact_shake_enabled"])
        self.assertFalse(std["flash_cut_enabled"])
        self.assertFalse(std["neon_divider_enabled"])

        rem = step4_preview_render.resolve_remotion_config({})
        self.assertTrue(rem["enabled"])
        self.assertEqual(rem["project_dir"], "./remotion")
        self.assertEqual(rem["composition_id"], "EsportsGlitchOverlay")
        self.assertEqual(rem["fps"], 60)
        self.assertEqual(rem["codec"], "prores")
        self.assertEqual(rem["timeout_seconds"], 180)
        self.assertTrue(rem["fallback_to_ffmpeg"])

    def test_prx_vfx_filtergraph_emits_rgb_glitch_shake_flash_speed_ramp_and_neon_divider(self) -> None:
        markers = [
            {"timeline_time": 2.8, "label": "[GLITCH_HIT]", "note": "headshot"},
            {"timeline_time": 4.4, "label": "[IMPACT_SHAKE]", "note": "clutch boom"},
            {"timeline_time": 5.6, "label": "[FLASH_CUT]", "note": "whiff reveal"},
            {"timeline_time": 6.8, "label": "[KILL_BANNER]", "note": "ACE!"},
            {"timeline_time": 7.6, "label": "[SPEED_RAMP]", "note": "flick"},
            {"timeline_time": 8.8, "label": "[TRANSITION_GLITCH]", "note": "scene cut"},
        ]
        fg = step4_preview_render.build_ffmpeg_filtergraph(
            timeline_segments=_sample_segments(with_teaser=True),
            media_info={"mic_audio_order": 1, "game_audio_order": 2},
            obs_layout=_sample_obs_layout("split_webcam"),
            resolve_cfg={"width": 1080, "height": 1920, "fps": 60},
            audio_cfg={"game_mix_volume": 0.85},
            ass_filename="preview_burn.ass",
            render_cfg={"vfx": {"profile": "prx_glitch", "rgb_glitch_shift_px": 10, "impact_shake_px": 14}},
            total_duration=10.0,
            timeline_markers=markers,
        )
        # RGB chromatic split gated by enable='between(t,...)'
        self.assertIn("rgbashift=rh=10:bh=-10:rv=2:bv=-2:edge=smear:enable='between(t,", fg)
        # Teaser cut at 1.8s also gets RGB glitch burst (1.740..1.920)
        self.assertIn("between(t,1.740,1.920)", fg)
        # Borderless micro impact camera shake (overscan 1108x1948 + damped sin/cos crop)
        self.assertIn("scale=1108:1948:flags=bicubic,crop=w=1080:h=1920:x='clip(14+(", fg)
        self.assertIn("exp(-12*(t-", fg)
        self.assertIn("sin(2*PI*24*(t-", fg)
        # Crisp impact flash on [FLASH_CUT] and [KILL_BANNER]
        self.assertIn("eq=brightness='min(0.35,0.1400*exp(-pow((t-", fg)
        # Speed ramp dramatic contrast/saturation grade without altering PTS
        self.assertIn("eq=contrast=", fg)
        self.assertIn(":saturation=", fg)
        # Neon cyber divider layered cleanly on top of base 4px bezel (backward-compatible)
        self.assertIn("drawbox=x=0:y=1258:w=1080:h=4:color=0x16161E@0.92:t=fill", fg)
        self.assertIn("color=0x00E5FF@0.88", fg)
        self.assertIn("color=0xFF2E93@0.45", fg)
        # Subtitles locked AFTER [vlayout] composition & VFX
        self.assertIn("[vlayout]setsar=1,fps=60,ass=preview_burn.ass,format=yuv420p[vout];", fg)

    def test_standard_profile_disables_prx_vfx_layers(self) -> None:
        markers = [
            {"timeline_time": 3.0, "label": "[GLITCH_HIT]", "note": "shot"},
            {"timeline_time": 5.0, "label": "[IMPACT_SHAKE]", "note": "boom"},
            {"timeline_time": 7.0, "label": "[FLASH_CUT]", "note": "flash"},
        ]
        fg = step4_preview_render.build_ffmpeg_filtergraph(
            timeline_segments=_sample_segments(with_teaser=True),
            media_info={"mic_audio_order": 1, "game_audio_order": None},
            obs_layout=_sample_obs_layout("split_webcam"),
            resolve_cfg={"width": 1080, "height": 1920, "fps": 60},
            audio_cfg={},
            ass_filename="preview_burn.ass",
            render_cfg={"vfx": {"profile": "standard"}},
            total_duration=10.0,
            timeline_markers=markers,
        )
        self.assertNotIn("rgbashift", fg)
        self.assertNotIn("scale=1108:1948", fg)
        self.assertNotIn("color=0x00E5FF", fg)
        self.assertIn("drawbox=x=0:y=1258:w=1080:h=4:color=0x16161E@0.92:t=fill[vlayout];", fg)

    def test_clean_master_filtergraph_omits_ass_filter(self) -> None:
        fg = step4_preview_render.build_ffmpeg_filtergraph(
            timeline_segments=_sample_segments(with_teaser=True),
            media_info={"mic_audio_order": 1, "game_audio_order": 2},
            obs_layout=_sample_obs_layout("split_webcam"),
            resolve_cfg={"width": 1080, "height": 1920, "fps": 60},
            audio_cfg={"game_mix_volume": 0.85},
            ass_filename=None,
            render_cfg={"vfx": {"profile": "prx_glitch"}},
            total_duration=10.0,
            timeline_markers=[{"timeline_time": 4.0, "label": "[GLITCH_HIT]", "note": "flick"}],
        )
        self.assertIsNone(re.search(r"(?:^|[,;\n])ass=", fg))
        self.assertIn("rgbashift=", fg)
        self.assertIn("[vlayout]setsar=1,fps=60,format=yuv420p[vout];", fg)

    def test_extended_sfx_assets_and_graceful_fallbacks(self) -> None:
        markers = [
            {"timeline_time": 1.2, "label": "[GLITCH_HIT]", "note": "flick"},
            {"timeline_time": 2.6, "label": "[IMPACT_SHAKE]", "note": "slam"},
            {"timeline_time": 4.0, "label": "[FLASH_CUT]", "note": "flash"},
            {"timeline_time": 5.5, "label": "[SPEED_RAMP]", "note": "slow"},
            {"timeline_time": 7.2, "label": "[KILL_BANNER]", "note": "ACE"},
        ]
        # Case 1: All new optional SFX files exist
        with tempfile.TemporaryDirectory() as td:
            sfx_dir = Path(td)
            for name in ("boom.wav", "whoosh.wav", "glitch.wav", "riser.wav", "hitmarker.wav", "bass_drop.wav"):
                (sfx_dir / name).write_bytes(b"RIFF")
            events = step4_preview_render.collect_sfx_events(sfx_dir, markers, total_duration=10.0)
            names = [p.name for _, p in events]
            self.assertEqual(names, ["glitch.wav", "bass_drop.wav", "hitmarker.wav", "riser.wav", "hitmarker.wav"])

        # Case 2: Only legacy boom.wav + whoosh.wav exist -> clean fallback
        with tempfile.TemporaryDirectory() as td:
            sfx_dir = Path(td)
            (sfx_dir / "boom.wav").write_bytes(b"RIFF")
            (sfx_dir / "whoosh.wav").write_bytes(b"RIFF")
            events = step4_preview_render.collect_sfx_events(sfx_dir, markers, total_duration=10.0)
            names = [p.name for _, p in events]
            self.assertEqual(names, ["whoosh.wav", "boom.wav", "whoosh.wav", "whoosh.wav", "boom.wav"])


class TestCleanMasterRemotionAndPhase2Burn(unittest.TestCase):
    def test_clean_master_render_and_run_step4_contract(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pkg, media_info, cfg = _make_package(tmp, with_burn_ass=False)
            run_dir = tmp / "Workspace" / "run_01"
            step3_data = {"run_id": "run_01", "media_info": media_info, "packages": [pkg]}

            captured_cmds: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                captured_cmds.append(cmd)
                Path(cmd[-1]).write_bytes(b"CLEAN_MP4_BYTES")
                return mock.Mock(returncode=0)

            # Simulate scripts.render_remotion_overlay missing -> graceful fallback to pure FFmpeg VFX
            with _patch_remotion_import(side_effect=ImportError("no remotion")):
                with mock.patch.object(step4_preview_render, "run_command", side_effect=fake_run):
                    step4_out = step4_preview_render.run_step4(
                        config=cfg,
                        step3_data=step3_data,
                        run_dir=run_dir,
                        burn_subtitles=False,
                        output_suffix="_clean",
                    )

            self.assertEqual(len(captured_cmds), 1)
            out_path = Path(captured_cmds[0][-1])
            self.assertEqual(out_path.name, "2026-12-26_clip_01_clean.mp4")
            self.assertTrue(out_path.exists())

            fc_idx = captured_cmds[0].index("-filter_complex")
            fg_text = captured_cmds[0][fc_idx + 1]
            self.assertIsNone(re.search(r"(?:^|[,;\n])ass=", fg_text))
            self.assertIn("rgbashift=", fg_text)

            clip_out = step4_out["rendered_clips"][0]
            self.assertFalse(clip_out["subtitles_burned"])
            self.assertEqual(clip_out["clean_mp4_path"], str(out_path.resolve()))
            self.assertEqual(clip_out["mp4_path"], str(out_path.resolve()))

    def test_remotion_overlay_compositing_input_index_and_non_caption_props(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pkg, media_info, cfg = _make_package(tmp, with_burn_ass=True)
            bgm_dir = tmp / "bgm" / "clutch"
            bgm_dir.mkdir(parents=True)
            (bgm_dir / "track01.mp3").write_bytes(b"ID3")
            cfg["resolved_paths"]["bgm_dir"] = tmp / "bgm"
            cfg["render"]["bgm_enabled"] = True

            seen_props: dict = {}

            def fake_render_overlay(props_json_path, output_path, remotion_cfg=None, logger=None):
                seen_props.update(json.loads(Path(props_json_path).read_text(encoding="utf-8")))
                Path(output_path).write_bytes(b"PRORES4444_ALPHA")
                return Path(output_path)

            fake_rem_mod = types.SimpleNamespace(render_overlay_mov=fake_render_overlay)
            captured_cmds: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                captured_cmds.append(cmd)
                Path(cmd[-1]).write_bytes(b"MP4_WITH_REMOTION")
                return mock.Mock(returncode=0)

            with _patch_remotion_import(return_value=fake_rem_mod):
                with mock.patch.object(step4_preview_render, "run_command", side_effect=fake_run):
                    mp4_path, _ = step4_preview_render.render_clip_preview(
                        package=pkg,
                        media_info=media_info,
                        config=cfg,
                        output_dir=cfg["resolved_paths"]["output_shorts_dir"],
                        burn_subtitles=False,
                        output_suffix="_clean",
                    )

            self.assertTrue(mp4_path.exists())
            # Clean master must request non-caption Remotion overlay
            self.assertFalse(seen_props["renderCaptions"])
            self.assertEqual(seen_props["width"], 1080)
            self.assertEqual(seen_props["height"], 1920)
            self.assertEqual(seen_props["splitTopHeight"], 1260)

            cmd = captured_cmds[0]
            # Count -i inputs: input 0 = raw video, 1 = BGM, 2..N-1 = SFX, N = remotion_overlay.mov
            input_paths = [cmd[i + 1] for i, tok in enumerate(cmd) if tok == "-i"]
            self.assertTrue(input_paths[-1].endswith("remotion_overlay.mov"))
            overlay_idx = len(input_paths) - 1
            fg_text = cmd[cmd.index("-filter_complex") + 1]
            self.assertIn(f"[{overlay_idx}:v]setpts=PTS-STARTPTS,scale=1080:1920,fps=60,setsar=1[vrem_ov];", fg_text)
            self.assertIn("[vrem_ov]overlay=shortest=1:format=auto[vlayout];", fg_text)

    def test_burn_subtitles_on_clean_master_ass_path_and_cpu_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pkg, _, cfg = _make_package(tmp, with_burn_ass=True)
            clean_mp4 = tmp / "Output_Shorts" / "2026-12-26_clip_01_clean.mp4"
            clean_mp4.write_bytes(b"CLEAN")
            ass_path = Path(pkg["burn_ass_path"])
            final_mp4 = tmp / "Output_Shorts" / "2026-12-26_clip_01.mp4"

            calls: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                calls.append(cmd)
                if "h264_nvenc" in cmd:
                    raise pipeline_utils.SubprocessError("NVENC unavailable", cmd=cmd, returncode=1)
                Path(cmd[-1]).write_bytes(b"FINAL_SUBBED_MP4")
                return mock.Mock(returncode=0)

            with mock.patch("step4_preview_render.run_command", side_effect=fake_run):
                result = step4_preview_render.burn_subtitles_on_clean_master(
                    clean_mp4=clean_mp4,
                    ass_path=ass_path,
                    output_mp4=final_mp4,
                    config=cfg,
                )

            self.assertEqual(result, final_mp4.resolve())
            self.assertTrue(final_mp4.exists())
            self.assertEqual(len(calls), 2)
            # Fast pass keeps mastered audio untouched (-c:a copy) and uses ass= with fontsdir
            for c in calls:
                self.assertIn("-c:a", c)
                self.assertEqual(c[c.index("-c:a") + 1], "copy")
                vf_arg = c[c.index("-vf") + 1]
                self.assertIn("ass=preview_burn.ass:fontsdir=", vf_arg)
            self.assertIn("h264_nvenc", calls[0])
            self.assertIn("libx264", calls[1])

    def test_burn_subtitles_on_clean_master_remotion_captions_and_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pkg, _, cfg = _make_package(tmp, with_burn_ass=True)
            clean_mp4 = tmp / "Output_Shorts" / "2026-12-26_clip_01_clean.mp4"
            clean_mp4.write_bytes(b"CLEAN")
            ass_path = Path(pkg["burn_ass_path"])
            cap_json = Path(pkg["package_dir"]) / "remotion_captions.json"
            cap_json.write_text(json.dumps({"renderCaptions": True, "captions": []}), encoding="utf-8")
            final_mp4 = tmp / "Output_Shorts" / "2026-12-26_clip_01_rem.mp4"

            # 1. Remotion caption overlay succeeds -> overlay=shortest=1:format=auto with -c:a copy
            def fake_cap_render(props_json_path, output_path, remotion_cfg=None, logger=None):
                Path(output_path).write_bytes(b"REMOTION_CAPS_MOV")
                return Path(output_path)

            fake_rem_mod = types.SimpleNamespace(render_overlay_mov=fake_cap_render)
            cmds_ok: list[list[str]] = []

            def fake_run_ok(cmd, **kwargs):
                cmds_ok.append(cmd)
                Path(cmd[-1]).write_bytes(b"FINAL_REM_MP4")
                return mock.Mock(returncode=0)

            with _patch_remotion_import(return_value=fake_rem_mod):
                with mock.patch.object(step4_preview_render, "run_command", side_effect=fake_run_ok):
                    step4_preview_render.burn_subtitles_on_clean_master(
                        clean_mp4=clean_mp4,
                        ass_path=ass_path,
                        output_mp4=final_mp4,
                        config=cfg,
                        remotion_caption_json=cap_json,
                    )

            self.assertEqual(len(cmds_ok), 1)
            self.assertIn("-filter_complex", cmds_ok[0])
            self.assertIn("overlay=shortest=1:format=auto", cmds_ok[0][cmds_ok[0].index("-filter_complex") + 1])
            self.assertEqual(cmds_ok[0][cmds_ok[0].index("-c:a") + 1], "copy")

            # 2. Remotion returns None -> gracefully falls back to FFmpeg ass= burn
            fake_rem_none = types.SimpleNamespace(render_overlay_mov=lambda *a, **kw: None)
            cmds_fb: list[list[str]] = []

            def fake_run_fb(cmd, **kwargs):
                cmds_fb.append(cmd)
                Path(cmd[-1]).write_bytes(b"FINAL_ASS_FALLBACK")
                return mock.Mock(returncode=0)

            final_fb = tmp / "Output_Shorts" / "2026-12-26_clip_01_fb.mp4"
            with _patch_remotion_import(return_value=fake_rem_none):
                with mock.patch.object(step4_preview_render, "run_command", side_effect=fake_run_fb):
                    step4_preview_render.burn_subtitles_on_clean_master(
                        clean_mp4=clean_mp4,
                        ass_path=ass_path,
                        output_mp4=final_fb,
                        config=cfg,
                        remotion_caption_json=cap_json,
                    )

            self.assertEqual(len(cmds_fb), 1)
            self.assertIn("-vf", cmds_fb[0])
            self.assertIn("ass=preview_burn.ass", cmds_fb[0][cmds_fb[0].index("-vf") + 1])

    def test_burn_subtitles_on_clean_master_resolves_relative_paths(self) -> None:
        import os

        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td).resolve()
            pkg, _, cfg = _make_package(tmp, with_burn_ass=True)
            clean_abs = tmp / "Output_Shorts" / "2026-12-26_clip_01_clean.mp4"
            clean_abs.write_bytes(b"CLEAN")
            ass_abs = Path(pkg["burn_ass_path"]).resolve()
            cap_abs = (Path(pkg["package_dir"]) / "remotion_captions.json").resolve()
            cap_abs.write_text(json.dumps({"renderCaptions": True, "captions": []}), encoding="utf-8")
            out_abs = tmp / "final_out" / "subbed.mp4"

            captured: list[tuple[list[str], Path]] = []

            def fake_run(cmd, **kwargs):
                captured.append((cmd, Path(kwargs["cwd"])))
                Path(cmd[-1]).write_bytes(b"SUBBED")
                return mock.Mock(returncode=0)

            seen_cap_json: list[Path] = []

            def fake_cap_render(props_json_path, output_path, remotion_cfg=None, logger=None):
                seen_cap_json.append(Path(props_json_path))
                return None  # Trigger ASS fallback while still validating props path resolution

            fake_rem_mod = types.SimpleNamespace(render_overlay_mov=fake_cap_render)

            prev_cwd = os.getcwd()
            try:
                os.chdir(tmp)
                rel_clean = Path("Output_Shorts/2026-12-26_clip_01_clean.mp4")
                rel_ass = Path("Resolve_Imports/2026-12-26_clip_01/preview_burn.ass")
                rel_out = Path("final_out/subbed.mp4")
                rel_cap = Path("Resolve_Imports/2026-12-26_clip_01/remotion_captions.json")

                with _patch_remotion_import(return_value=fake_rem_mod):
                    with mock.patch.object(step4_preview_render, "run_command", side_effect=fake_run):
                        result = step4_preview_render.burn_subtitles_on_clean_master(
                            clean_mp4=rel_clean,
                            ass_path=rel_ass,
                            output_mp4=rel_out,
                            config=cfg,
                            remotion_caption_json=rel_cap,
                        )
            finally:
                os.chdir(prev_cwd)

            self.assertEqual(result, out_abs)
            self.assertTrue(out_abs.is_file())
            self.assertEqual(len(seen_cap_json), 1)
            self.assertTrue(seen_cap_json[0].is_absolute())
            self.assertEqual(seen_cap_json[0], cap_abs)

            self.assertEqual(len(captured), 1)
            cmd, used_cwd = captured[0]
            self.assertEqual(used_cwd, ass_abs.parent)
            in_arg = Path(cmd[cmd.index("-i") + 1])
            out_arg = Path(cmd[-1])
            self.assertTrue(in_arg.is_absolute())
            self.assertTrue(out_arg.is_absolute())
            self.assertEqual(in_arg, clean_abs)
            self.assertEqual(out_arg, out_abs)

    def test_backward_compat_default_burn_and_gameplay_only_vfx(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            pkg, media_info, cfg = _make_package(tmp, with_burn_ass=True)
            pkg["obs_layout"] = _sample_obs_layout("gameplay_only")
            run_dir = tmp / "Workspace" / "run_compat"
            step3_data = {"run_id": "run_compat", "media_info": media_info, "packages": [pkg]}

            cmds: list[list[str]] = []

            def fake_run(cmd, **kwargs):
                cmds.append(cmd)
                Path(cmd[-1]).write_bytes(b"PREVIEW_MP4")
                return mock.Mock(returncode=0)

            with _patch_remotion_import(side_effect=ImportError("no remotion")):
                with mock.patch.object(step4_preview_render, "run_command", side_effect=fake_run):
                    out = step4_preview_render.run_step4(cfg, step3_data, run_dir)

            self.assertEqual(len(cmds), 1)
            self.assertEqual(Path(cmds[0][-1]).name, "2026-12-26_clip_01.mp4")
            fg = cmds[0][cmds[0].index("-filter_complex") + 1]
            self.assertIn("ass=preview_burn.ass", fg)
            self.assertNotIn("vstack=inputs=2", fg)
            self.assertNotIn("color=0x00E5FF", fg)
            self.assertIn("rgbashift=", fg)
            clip_out = out["rendered_clips"][0]
            self.assertTrue(clip_out["subtitles_burned"])
            self.assertNotIn("clean_mp4_path", clip_out)

    def test_prompt_and_esports_vfx_skill_include_required_markers(self) -> None:
        prompt_text = (PROJECT_ROOT / "prompts" / "gemma4_editor_system.txt").read_text(encoding="utf-8")
        for marker in ("GLITCH_HIT", "IMPACT_SHAKE", "FLASH_CUT", "SPEED_RAMP", "KILL_BANNER", "TRANSITION_GLITCH"):
            self.assertIn(marker, prompt_text)

        skill_path = PROJECT_ROOT / ".gemini" / "skills" / "esports-vfx-director" / "SKILL.md"
        self.assertTrue(skill_path.is_file())
        skill_text = skill_path.read_text(encoding="utf-8")
        self.assertIn("EsportsGlitchOverlay", skill_text)
        self.assertIn("burn_subtitles_on_clean_master", skill_text)


if __name__ == "__main__":
    unittest.main()
