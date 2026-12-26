"""Offline unit tests for Remotion esports overlay bridge and schema contract.

Runs cleanly without Node.js or remotion/node_modules by mocking subprocess & binary discovery.
Compatible with both ``pytest`` and ``python3 -m unittest``.
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.render_remotion_overlay import (
    build_remotion_props,
    classify_word_hype,
    main as cli_main,
    render_overlay_mov,
)


def _sample_package() -> dict:
    return {
        "package_name": "2026-05-01_clip_01",
        "obs_layout": {
            "mode": "split_webcam",
            "split_top_height": 1260,
            "split_bottom_height": 660,
        },
        "clip": {
            "clip_id": "clip_01",
            "category": "intense_clutch",
            "hook_options": ["คลัทช์ 1v4 Site A โคตรตึง!"],
        },
        "timeline_plan": {
            "fps": 60,
            "total_duration": 12.5,
            "hook_title": "คลัทช์ 1v4 Site A โคตรตึง!",
            "timeline_markers": [
                {"timeline_time": 0.0, "label": "[HOOK]", "note": "Opening hook"},
                {"timeline_time": 2.4, "label": "[GLITCH_HIT]", "note": "Headshot flick"},
                {"timeline_time": 2.45, "label": "[KILL_BANNER]", "note": "HEADSHOT // 1v3"},
                {"timeline_time": 5.1, "label": "IMPACT_SHAKE", "note": "Double kill"},
            ],
            "subtitles": [
                {
                    "start": 0.5,
                    "end": 2.2,
                    "text": "เฮ้ย แตกไปหนึ่ง คลัทช์สวย!",
                    "words": [
                        {"text": "เฮ้ย", "start": 0.5, "end": 0.9},
                        {"text": "แตกไป", "start": 0.9, "end": 1.4},
                        {"text": "คลัทช์", "start": 1.4, "end": 1.8},
                        {"text": "สวย!", "start": 1.8, "end": 2.2},
                    ],
                }
            ],
        },
    }


class TestBuildRemotionProps(unittest.TestCase):
    def test_clean_master_props_schema_and_no_captions(self) -> None:
        pkg = _sample_package()
        render_cfg = {
            "vfx": {"profile": "prx_glitch", "neon_divider_enabled": True},
            "remotion": {"enabled": True, "fps": 60, "theme": "prx"},
        }
        props = build_remotion_props(pkg, render_cfg, render_captions=False)

        expected_keys = {
            "width",
            "height",
            "fps",
            "durationInFrames",
            "hookTitle",
            "category",
            "theme",
            "splitTopHeight",
            "showNeonDivider",
            "renderCaptions",
            "markers",
            "captions",
        }
        self.assertEqual(set(props.keys()), expected_keys)
        self.assertEqual(props["width"], 1080)
        self.assertEqual(props["height"], 1920)
        self.assertEqual(props["fps"], 60)
        self.assertEqual(props["durationInFrames"], 750)
        self.assertEqual(props["hookTitle"], "คลัทช์ 1v4 Site A โคตรตึง!")
        self.assertEqual(props["category"], "intense_clutch")
        self.assertEqual(props["theme"], "prx")
        self.assertEqual(props["splitTopHeight"], 1260)
        self.assertTrue(props["showNeonDivider"])
        self.assertFalse(props["renderCaptions"])
        self.assertEqual(props["captions"], [])

        # Markers sorted & bracket-normalized
        self.assertEqual(len(props["markers"]), 4)
        self.assertEqual(props["markers"][1], {"time": 2.4, "label": "[GLITCH_HIT]", "note": "Headshot flick"})
        self.assertEqual(props["markers"][3]["label"], "[IMPACT_SHAKE]")

    def test_captions_enabled_normalizes_words_and_hype_roles(self) -> None:
        pkg = _sample_package()
        props = build_remotion_props(
            pkg,
            render_cfg={"remotion": {"theme": "fullsense"}},
            render_captions=True,
        )

        self.assertTrue(props["renderCaptions"])
        self.assertEqual(props["theme"], "fullsense")
        self.assertEqual(len(props["captions"]), 1)
        words = props["captions"][0]["words"]
        self.assertEqual([w["word"] for w in words], ["เฮ้ย", "แตกไป", "คลัทช์", "สวย!"])
        self.assertEqual(words[0]["hype"], "normal")
        self.assertEqual(words[1]["hype"], "danger")
        self.assertEqual(words[2]["hype"], "play")
        self.assertEqual(words[3]["hype"], "play")

    def test_explicit_captions_preserve_preassigned_hype(self) -> None:
        pkg = _sample_package()
        custom_caps = [
            {
                "start": 1.0,
                "end": 2.0,
                "text": "Ace!",
                "words": [{"word": "Ace!", "start": 1.0, "end": 2.0, "hype": "danger"}],
            }
        ]
        props = build_remotion_props(pkg, render_cfg={}, render_captions=True, captions=custom_caps)
        self.assertEqual(props["captions"][0]["words"][0]["hype"], "danger")

    def test_gameplay_only_hides_neon_divider(self) -> None:
        pkg = _sample_package()
        pkg["obs_layout"]["mode"] = "gameplay_only"
        props = build_remotion_props(pkg, render_cfg={"vfx": {"neon_divider_enabled": True}})
        self.assertFalse(props["showNeonDivider"])

    def test_classify_word_hype(self) -> None:
        self.assertEqual(classify_word_hype("headshot"), "danger")
        self.assertEqual(classify_word_hype("แตกเลย"), "danger")
        self.assertEqual(classify_word_hype("clutch"), "play")
        self.assertEqual(classify_word_hype("1v4"), "play")
        self.assertEqual(classify_word_hype("สวัสดี"), "normal")


class TestRenderOverlayMov(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.project_dir = self.root / "remotion"
        (self.project_dir / "node_modules").mkdir(parents=True, exist_ok=True)
        self.props_path = self.root / "props.json"
        self.props_path.write_text(
            json.dumps(build_remotion_props(_sample_package(), {}, render_captions=False)),
            encoding="utf-8",
        )
        self.logger = logging.getLogger("test_remotion_overlay")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_prores_render_command_and_success(self) -> None:
        out_mov = self.root / "out" / "overlay.mov"
        captured: dict = {}

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            captured["kwargs"] = kwargs
            out_mov.parent.mkdir(parents=True, exist_ok=True)
            out_mov.write_bytes(b"FAKE_PRORES_4444")
            return subprocess.CompletedProcess(cmd, 0, stdout="rendered", stderr="")

        with mock.patch("scripts.render_remotion_overlay.shutil.which", return_value="/usr/local/bin/npx"):
            with mock.patch("scripts.render_remotion_overlay.subprocess.run", side_effect=fake_run):
                result = render_overlay_mov(
                    props_json_path=self.props_path,
                    output_path=out_mov,
                    remotion_cfg={
                        "project_dir": str(self.project_dir),
                        "composition_id": "EsportsGlitchOverlay",
                        "codec": "prores",
                        "timeout_seconds": 90,
                    },
                    logger=self.logger,
                )

        self.assertEqual(result, out_mov.resolve())
        cmd = captured["cmd"]
        self.assertEqual(cmd[0], "/usr/local/bin/npx")
        self.assertEqual(cmd[1:5], ["remotion", "render", "src/index.ts", "EsportsGlitchOverlay"])
        self.assertEqual(cmd[5], str(out_mov.resolve()))
        self.assertIn(f"--props={self.props_path.resolve()}", cmd)
        self.assertIn("--codec=prores", cmd)
        self.assertIn("--prores-profile=4444", cmd)
        self.assertIn("--image-format=png", cmd)
        self.assertIn("--pixel-format=yuva444p10le", cmd)
        self.assertEqual(captured["kwargs"]["cwd"], str(self.project_dir.resolve()))
        self.assertEqual(captured["kwargs"]["timeout"], 90)

    def test_vp9_codec_uses_webm_and_yuva420p(self) -> None:
        out_mov = self.root / "out" / "overlay.mov"
        expected_webm = out_mov.with_suffix(".webm").resolve()
        captured: dict = {}

        def fake_run(cmd, **kwargs):
            captured["cmd"] = cmd
            expected_webm.parent.mkdir(parents=True, exist_ok=True)
            expected_webm.write_bytes(b"FAKE_VP9_WEBM")
            return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")

        with mock.patch("scripts.render_remotion_overlay.shutil.which", return_value="/usr/local/bin/npx"):
            with mock.patch("scripts.render_remotion_overlay.subprocess.run", side_effect=fake_run):
                result = render_overlay_mov(
                    props_json_path=self.props_path,
                    output_path=out_mov,
                    remotion_cfg={
                        "project_dir": str(self.project_dir),
                        "codec": "vp9",
                    },
                    logger=self.logger,
                )

        self.assertEqual(result, expected_webm)
        cmd = captured["cmd"]
        self.assertIn("--codec=vp9", cmd)
        self.assertIn("--image-format=png", cmd)
        self.assertIn("--pixel-format=yuva420p", cmd)
        self.assertNotIn("--prores-profile=4444", cmd)

    def test_missing_node_modules_falls_back_cleanly(self) -> None:
        empty_proj = self.root / "remotion_no_deps"
        empty_proj.mkdir()
        out_mov = self.root / "overlay.mov"

        with self.assertLogs("test_remotion_overlay", level="WARNING") as cm:
            res = render_overlay_mov(
                props_json_path=self.props_path,
                output_path=out_mov,
                remotion_cfg={"project_dir": str(empty_proj), "fallback_to_ffmpeg": True},
                logger=self.logger,
            )

        self.assertIsNone(res)
        self.assertTrue(any("node_modules" in line for line in cm.output))

    def test_missing_npx_falls_back_cleanly_or_raises_when_strict(self) -> None:
        out_mov = self.root / "overlay.mov"
        with mock.patch("scripts.render_remotion_overlay.shutil.which", return_value=None):
            res = render_overlay_mov(
                props_json_path=self.props_path,
                output_path=out_mov,
                remotion_cfg={"project_dir": str(self.project_dir), "fallback_to_ffmpeg": True},
                logger=self.logger,
            )
            self.assertIsNone(res)

            with self.assertRaises(FileNotFoundError):
                render_overlay_mov(
                    props_json_path=self.props_path,
                    output_path=out_mov,
                    remotion_cfg={"project_dir": str(self.project_dir), "fallback_to_ffmpeg": False},
                    logger=self.logger,
                )

    def test_disabled_config_returns_none_without_running_subprocess(self) -> None:
        out_mov = self.root / "overlay.mov"
        with mock.patch("scripts.render_remotion_overlay.subprocess.run") as run_mock:
            res = render_overlay_mov(
                props_json_path=self.props_path,
                output_path=out_mov,
                remotion_cfg={"enabled": False, "project_dir": str(self.project_dir)},
                logger=self.logger,
            )
        self.assertIsNone(res)
        run_mock.assert_not_called()

    def test_nonzero_exit_and_timeout_fallback_cleanly(self) -> None:
        out_mov = self.root / "overlay.mov"
        with mock.patch("scripts.render_remotion_overlay.shutil.which", return_value="/usr/local/bin/npx"):
            with mock.patch(
                "scripts.render_remotion_overlay.subprocess.run",
                return_value=subprocess.CompletedProcess(["npx"], 1, stdout="", stderr="Chromium crash"),
            ):
                res = render_overlay_mov(
                    props_json_path=self.props_path,
                    output_path=out_mov,
                    remotion_cfg={"project_dir": str(self.project_dir), "fallback_to_ffmpeg": True},
                    logger=self.logger,
                )
                self.assertIsNone(res)

            with mock.patch(
                "scripts.render_remotion_overlay.subprocess.run",
                side_effect=subprocess.TimeoutExpired(["npx"], 10),
            ):
                res_to = render_overlay_mov(
                    props_json_path=self.props_path,
                    output_path=out_mov,
                    remotion_cfg={"project_dir": str(self.project_dir), "fallback_to_ffmpeg": True},
                    logger=self.logger,
                )
                self.assertIsNone(res_to)

    def test_cli_generates_props_from_package(self) -> None:
        pkg_path = self.root / "clip_package.json"
        pkg_path.write_text(json.dumps(_sample_package(), ensure_ascii=False), encoding="utf-8")
        written_props = self.root / "generated_props.json"
        rc = cli_main(["--package", str(pkg_path), "--write-props", str(written_props), "--render-captions"])
        self.assertEqual(rc, 0)
        data = json.loads(written_props.read_text(encoding="utf-8"))
        self.assertTrue(data["renderCaptions"])
        self.assertEqual(data["width"], 1080)
        self.assertEqual(len(data["captions"]), 1)


class TestRemotionProjectStructure(unittest.TestCase):
    def test_required_remotion_files_and_exports_exist(self) -> None:
        remotion_root = PROJECT_ROOT / "remotion"
        required_files = [
            "package.json",
            "tsconfig.json",
            "remotion.config.ts",
            "README.md",
            "src/index.ts",
            "src/Root.tsx",
            "src/types.ts",
            "src/compositions/EsportsGlitchOverlay.tsx",
            "src/components/GlitchTitle.tsx",
            "src/components/ImpactGlitchBurst.tsx",
            "src/components/KillBannerHUD.tsx",
            "src/components/NeonDivider.tsx",
            "src/components/KineticCaptions.tsx",
        ]
        for rel in required_files:
            path = remotion_root / rel
            self.assertTrue(path.is_file(), f"Missing required Remotion file: {rel}")

        pkg_json = json.loads((remotion_root / "package.json").read_text(encoding="utf-8"))
        self.assertIn("remotion", pkg_json.get("dependencies", {}))
        self.assertIn("@remotion/cli", pkg_json.get("devDependencies", {}))

        readme_text = (remotion_root / "README.md").read_text(encoding="utf-8")
        self.assertIn("npx skills add remotion-dev/skills", readme_text)
        self.assertIn("WARIT-PC", readme_text)

        types_text = (remotion_root / "src/types.ts").read_text(encoding="utf-8")
        for field in (
            "width: number",
            "height: number",
            "fps: number",
            "durationInFrames: number",
            "hookTitle: string",
            "category: string",
            'theme: OverlayTheme',
            "splitTopHeight: number",
            "showNeonDivider: boolean",
            "renderCaptions: boolean",
            "markers: OverlayMarker[]",
            "captions: CaptionCue[]",
        ):
            self.assertIn(field, types_text)


if __name__ == "__main__":
    unittest.main()
