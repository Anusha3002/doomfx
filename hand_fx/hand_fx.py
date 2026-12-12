#!/usr/bin/env python3
"""
and this is our main
hand_fx: hand-gesture effects for your webcam or a video you already shot.

  open palm        glowing circles bloom on the hand
  "L" with both    a panel opens between your thumbs and index fingers
  (thumb + index out, other fingers curled)

Live from the webcam (q to quit, d to show/hide the debug dots):
    python3 hand_fx/hand_fx.py --live
    python3 hand_fx/hand_fx.py --live --panel assets/my_clip.mp4

On a video file (keeps the audio if ffmpeg is installed):
    python3 hand_fx/hand_fx.py my_video.mp4 result.mp4 --panel assets/my_art.png

Run it with --help to see every option.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time

import cv2

from effects import (DEFAULT_COLOR, FingerPanel, PalmCircles, PanelArt, hex_to_bgr)
from gestures import INDEX_TIP, THUMB_TIP, is_l_pose, is_open_palm, pose_name
from smoothing import Ease
from tracker import MODEL_PATH, HandTracker

# if you don't pass --panel, this clip is used (when it exists)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PANEL = os.path.join(REPO_ROOT, "assets", "doom_panel.mp4")


class Scene:
    """Holds the tracker and both effects, and turns one camera frame into one finished frame."""

    def __init__(self, width, height, a):
        self.a = a
        self.debug = a.debug
        color = a.color
        self.tracker = HandTracker(width, height, a.model, a.smooth)
        self.circles = PalmCircles(color)
        panel = a.panel
        if panel is None and os.path.exists(DEFAULT_PANEL):
            panel = DEFAULT_PANEL        # the clip that ships with the project
        self.art = PanelArt(panel, loop=a.panel_loop)
        self.panel = FingerPanel(self.art, a.panel_style, color)

        self.circle_amount = {"L": Ease(0.07, 0.18), "R": Ease(0.07, 0.18)}
        self.panel_amount = Ease(0.10, 0.12)
        self.panel_hold = 0.0       # keeps the panel up through a flickery frame or two
        self.panel_opened_at = 0.0
        self.t_prev = None

        self.force = None
        if a.force_panel:
            start, end = a.force_panel.split(":")
            self.force = (float(start), float(end))

    def process(self, frame, t):
        """Draws onto `frame` (BGR uint8) in place and returns it. `t` is seconds."""
        dt = 1 / 60 if self.t_prev is None else max(t - self.t_prev, 1e-3)
        self.t_prev = t
        a = self.a

        hands = self.tracker.update(frame, t)
        both = hands["L"] is not None and hands["R"] is not None

        # --- should the panel be open? ---
        in_forced_window = self.force is not None and self.force[0] <= t <= self.force[1]
        posing = both and is_l_pose(hands["L"]) and is_l_pose(hands["R"])
        self.panel_hold = 0.15 if (posing or (in_forced_window and both)) else max(self.panel_hold - dt, 0)
        want_panel = both and self.panel_hold > 0 and a.mode in ("both", "panel")

        if want_panel and self.panel_amount.value < 0.02:
            # it is just opening: rewind the clip so it always starts from the top
            self.art.restart()
            self.panel_opened_at = t
        opening = self.panel_amount.step(1.0 if want_panel else 0.0, dt)
        if opening > 0.01 and both:
            self.panel.draw(frame, hands, opening, t - self.panel_opened_at)

        # --- circles on open palms (not while the panel is up) ---
        for side in "LR":
            lm = hands[side]
            wants = (lm is not None and is_open_palm(lm) and a.mode in ("both", "circles")
                     and not want_panel)
            amount = self.circle_amount[side].step(1.0 if wants else 0.0, dt)
            if lm is not None:
                self.circles.draw(frame, lm, amount, t, a.glow)

        if self.debug:
            self._draw_debug(frame, hands)
        return frame

    @staticmethod
    def _draw_debug(frame, hands):
        for side in "LR":
            lm = hands[side]
            if lm is None:
                continue
            cv2.circle(frame, (int(lm[THUMB_TIP][0]), int(lm[THUMB_TIP][1])), 9, (0, 0, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, (int(lm[INDEX_TIP][0]), int(lm[INDEX_TIP][1])), 9, (255, 0, 0), -1, cv2.LINE_AA)
            cv2.putText(frame, f"{side}: {pose_name(lm)}", (int(lm[0][0]), int(lm[0][1]) + 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)


# running it


def open_camera(index, width, height):
    backend = cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY   # DirectShow opens faster on Windows
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        sys.exit(f"Could not open camera {index}. Try --list-cameras, then --camera N.\n"
                 "On a Mac, also check System Settings > Privacy & Security > Camera for your terminal app.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return cap


def list_cameras(max_index=5):
    found = False
    for i in range(max_index):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok:
                print(f"camera {i}: {frame.shape[1]}x{frame.shape[0]}")
                found = True
        cap.release()
    if not found:
        print("No cameras found.")


def run_live(a):
    cap = open_camera(a.camera, a.width, a.height)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    scene = Scene(W, H, a)
    writer = None
    if a.record:
        writer = cv2.VideoWriter(a.record, cv2.VideoWriter_fourcc(*"mp4v"), 30, (W, H))

    title = "hand_fx  (q = quit, d = debug dots)"
    start = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Lost the camera.")
            break
        if not a.no_mirror:
            frame = cv2.flip(frame, 1)
        frame = scene.process(frame, time.time() - start)
        if writer:
            writer.write(frame)
        cv2.imshow(title, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("d"):
            scene.debug = not scene.debug

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()


def run_video(a):
    cap = cv2.VideoCapture(a.input)
    if not cap.isOpened():
        sys.exit(f"Could not open {a.input}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    scene = Scene(W, H, a)

    silent = a.output + ".silent.mp4"
    writer = cv2.VideoWriter(silent, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    i, began = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        i += 1
        if t < a.start or (a.end and t > a.end):
            continue
        writer.write(scene.process(frame, t))
        if i % 60 == 0:
            print(f"\r{i}/{total} frames ({i / (time.time() - began):.1f} fps)", end="", flush=True)
    writer.release()
    print()

    if not shutil.which("ffmpeg"):
        os.replace(silent, a.output)
        print(f"Saved {a.output} (no ffmpeg found, so it is not H.264 and has no audio).")
        return
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", silent]
    trimmed = a.start or a.end
    if not trimmed:
        cmd += ["-i", a.input, "-map", "1:a?", "-c:a", "copy"]    # bring the original audio along
    cmd += ["-map", "0:v", "-c:v", "libx264", "-crf", "17", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-shortest", a.output]
    subprocess.run(cmd, check=True)
    os.remove(silent)
    print(f"Saved {a.output}")


def colour(text):
    try:
        return hex_to_bgr(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))


def parse_args():
    p = argparse.ArgumentParser(
        description="Hand-gesture effects for a webcam or a video file.",
        epilog="Live:  python3 hand_fx/hand_fx.py --live\n"
               "Video: python3 hand_fx/hand_fx.py in.mp4 out.mp4 --panel art.png",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", nargs="?", help="video to process (skip this for --live)")
    p.add_argument("output", nargs="?", help="where to save the result")

    g = p.add_argument_group("what to show")
    g.add_argument("--panel", metavar="FILE", help="image or video to show in the panel (default: assets/doom_panel.mp4)")
    g.add_argument("--panel-style", choices=["window", "stretch"], default="window",
                   help="window: art stays fixed and your fingers reveal it. stretch: art is squeezed into the shape")
    g.add_argument("--panel-loop", action="store_true",
                   help="repeat a panel video (default: play once from the start, then hold the last frame)")
    g.add_argument("--mode", choices=["both", "circles", "panel"], default="both")
    g.add_argument("--color", type=colour, default=DEFAULT_COLOR, metavar="HEX",
                   help="circle and edge colour, e.g. #ff3366 (default #aaff1e)")
    g.add_argument("--glow", type=float, default=1.0, help="circle brightness multiplier (default 1)")

    g = p.add_argument_group("live camera")
    g.add_argument("--live", action="store_true", help="use the webcam")
    g.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    g.add_argument("--list-cameras", action="store_true", help="show which camera numbers work, then exit")
    g.add_argument("--width", type=int, default=1280)
    g.add_argument("--height", type=int, default=720)
    g.add_argument("--no-mirror", action="store_true", help="don't flip the picture like a mirror")
    g.add_argument("--record", metavar="FILE", help="save what you see (no audio)")

    g = p.add_argument_group("video files")
    g.add_argument("--start", type=float, default=0.0, help="start at this many seconds")
    g.add_argument("--end", type=float, default=0.0, help="stop at this many seconds")
    g.add_argument("--force-panel", metavar="T0:T1",
                   help="open the panel between these seconds whenever both hands are visible, e.g. 7.4:10.8")

    g = p.add_argument_group("tuning")
    g.add_argument("--smooth", type=float, default=2.0, help="lower = steadier but laggier tracking (default 2)")
    g.add_argument("--model", default=MODEL_PATH, help="path to hand_landmarker.task (downloaded for you if missing)")
    g.add_argument("--debug", action="store_true", help="show thumb (red) and index (blue) dots and each hand's pose")
    return p.parse_args()


def main():
    a = parse_args()
    if a.list_cameras:
        list_cameras()
        return
    if a.live:
        run_live(a)
    elif a.input and a.output:
        run_video(a)
    else:
        print("Give it a video and an output file, or use --live. See --help.")
        sys.exit(1)


if __name__ == "__main__":
    main()
