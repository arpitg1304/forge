"""Generate silent 5 Hz contact sheets from local LeRobot v3 recordings."""

import argparse
from itertools import islice
from pathlib import Path

from PIL import Image, ImageDraw

from forge.formats.lerobot_v3.reader import LeRobotV3Reader

WINDOWS = {"aloha_mobile_cabinet": (0, 10, 12), "droid_100": (10, 20, 8)}


def sheets(path, name, out, *, followup=False):
    if followup and name != "aloha_mobile_cabinet":
        raise ValueError("The follow-up only covers Cabinet")
    first, last, duration = (30, 40, 12) if followup else WINDOWS[name]
    cabinet = name == "aloha_mobile_cabinet"
    cameras = (
        ["cam_left_wrist", "cam_right_wrist"]
        if cabinet
        else ["exterior_image_1_left", "wrist_image_left"]
    )
    w, h = (102, 58) if cabinet else (131, 74)
    for i, ep in enumerate(islice(LeRobotV3Reader().read_episodes(path), first, last), first):
        assert ep.episode_id == f"episode_{i:06d}"
        step = int(ep.fps) // 5
        board = Image.new("RGB", (w * 10, (h * 2 + 16) * (duration // 2)), "#131d28")
        draw = ImageDraw.Draw(board)
        for j, f in enumerate(islice(ep.frames(), 0, int(duration * ep.fps), step)):
            x = j % 10 * w
            y = j // 10 * (h * 2 + 16)
            draw.text((x + 3, y), f"{j:02d}  {j / 5:.1f}s", fill="white")
            for k, cam in enumerate(cameras):
                im = Image.fromarray(f.get_image(cam))
                if cabinet:
                    a, b = im.size
                    im = im.crop((int(a * 0.12), int(b * 0.43), int(a * 0.88), b))
                board.paste(im.resize((w, h)), (x, y + 15 + k * h))
        board.save(out / f"{name}-{i}.jpg", quality=92)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=WINDOWS)
    parser.add_argument("path", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--followup", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sheets(args.path, args.name, args.out, followup=args.followup)
