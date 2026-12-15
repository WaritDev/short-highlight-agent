"""Utility to compute OBS webcam crop coordinates (x, y, w, h) for config.yaml."""

from __future__ import annotations

import argparse


def compute_webcam_crop(
    source_w: int,
    source_h: int,
    cam_w: int,
    cam_h: int,
    corner: str,
    margin_x: int,
    margin_y: int,
) -> dict[str, int]:
    """Calculate exact x, y, w, h crop coordinates for a corner webcam overlay."""
    if corner == "bottom-right":
        x = max(0, source_w - cam_w - margin_x)
        y = max(0, source_h - cam_h - margin_y)
    elif corner == "bottom-left":
        x = max(0, margin_x)
        y = max(0, source_h - cam_h - margin_y)
    elif corner == "top-right":
        x = max(0, source_w - cam_w - margin_x)
        y = max(0, margin_y)
    elif corner == "top-left":
        x = max(0, margin_x)
        y = max(0, margin_y)
    else:
        raise ValueError(f"Unsupported corner: {corner}")

    return {"x": x, "y": y, "w": cam_w, "h": cam_h}


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute OBS webcam crop coordinates for config.yaml")
    parser.add_argument("--source-w", type=int, default=1920)
    parser.add_argument("--source-h", type=int, default=1080)
    parser.add_argument("--cam-w", type=int, default=480)
    parser.add_argument("--cam-h", type=int, default=270)
    parser.add_argument(
        "--corner",
        choices=["bottom-right", "bottom-left", "top-right", "top-left"],
        default="bottom-right",
    )
    parser.add_argument("--margin-x", type=int, default=20)
    parser.add_argument("--margin-y", type=int, default=30)
    args = parser.parse_args()

    crop = compute_webcam_crop(
        source_w=args.source_w,
        source_h=args.source_h,
        cam_w=args.cam_w,
        cam_h=args.cam_h,
        corner=args.corner,
        margin_x=args.margin_x,
        margin_y=args.margin_y,
    )
    print("Paste into config.yaml -> obs_layout.webcam_crop:")
    print(f"  webcam_crop:")
    print(f"    x: {crop['x']}")
    print(f"    y: {crop['y']}")
    print(f"    w: {crop['w']}")
    print(f"    h: {crop['h']}")


if __name__ == "__main__":
    main()
