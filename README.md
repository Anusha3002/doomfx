# doom_fx

So I have made hand-gesture effects for your webcam, written in Python. 
and now if you hold up an open palm, glowing circles bloom on it!! 
Make an "L" with both hands and a panel opens between your thumbs and index fingers, 
showing whatever picture or video you give it. (it comes with the clip I made, and you can swap in your own)

Inspired by Avengers: Doomsday coming out! If you found this through my Instagram video, this is the code
behind the hand effects. It's an unofficial fan project, not affiliated with Marvel or Disney.

I built this for a video where the panel plays a clip I made, but it works with anything:
a drawing, a looping animation, a clip from your own project.

Everything you see is drawn in code. The only machine learning in here is Google's
[MediaPipe](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) hand model,
which finds the 21 points on each hand. The rest is OpenCV and some maths :)

## The two gestures

| The gesture | and what happens on that action |
| --- | --- |
| **Open palm** (all five fingers out) | Rotating green rings and runes bloom on that palm. Lower or close your hand and they fade. |
| **"L" with both hands** (thumb and index out, other fingers curled) | A panel opens between your four fingertips. Drop the pose and it folds away. |

The panel has two looks:

- **window** (default): your video or picture stays fixed on the screen, and your fingers act
  as a window onto it. Move your hands and you see different parts.
- **stretch**: the whole picture gets squeezed into the shape between your fingers. (if you choose to go with a picture instead of a video)

If the panel art is a video, it starts from its first frame every time the panel opens, plays
once, and holds the last frame. Add `--panel-loop` to repeat it.

## Setup

You need Python 3.9 or newer and a webcam. I built and tested it on Python 3.13 with
mediapipe 0.10.32. So suit yourself ;)

```bash
git clone https://github.com/Anusha3002/doomfx.git
cd doomfx

python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
python3 -m pip install -r requirements.txt
```

The first run downloads the hand model (about 8 MB) into `hand_fx/models/`. After that it
works offline.

## Run it

Live, from your webcam/inbuilt camera (the panel plays `assets/doom_panel.mp4`):

```bash
python3 hand_fx/hand_fx.py --live
```

Press `q` to quit and `d` to show or hide the debug dots (they show where it sees your thumb
tips in red and index tips in blue, and what pose each hand is in).

With your own art in the panel:

```bash
python3 hand_fx/hand_fx.py --live --panel assets/my_clip.mp4
```

On a video you already recorded:

```bash
python3 hand_fx/hand_fx.py my_video.mp4 result.mp4 --panel assets/my_art.png
```

This keeps your audio if [ffmpeg](https://ffmpeg.org/) is installed. Without it you still get the
video, just without sound.

## Options

| Option | What it does |
| --- | --- |
| `--panel FILE` | Picture or video for the panel. Default is `assets/doom_panel.mp4`. |
| `--panel-style window\|stretch` | Window (default) or stretched. |
| `--panel-loop` | Repeat a panel video instead of holding its last frame. |
| `--mode both\|circles\|panel` | Turn one of the effects off. |
| `--color HEX` | Circle and edge color, like `--color "#ff3366"`. |
| `--glow N` | Circle brightness. Try 0.6 for subtle or 1.5 for loud. |
| `--camera N` | Which camera to use. |
| `--list-cameras` | Shows which camera numbers work. |
| `--width`, `--height` | Camera resolution (default 1280x720). |
| `--no-mirror` | Don't flip the live picture. |
| `--record FILE` | Save what you see in live mode (no sound). |
| `--start`, `--end` | Only process this part of a video, in seconds. |
| `--force-panel T0:T1` | Open the panel between those seconds whenever both hands are visible. Useful for videos where you didn't do the "L". |
| `--smooth N` | Lower is steadier but laggier tracking. Default 2. |
| `--debug` | Show the debug dots from the start. |

`python3 hand_fx/hand_fx.py --help` lists everything.

## Making art for the panel

- A 16:9 picture or clip at 1920x1080 is ideal. 1280x720 is the smallest I would use.
- In window mode, only the part inside your fingers shows, so fill the whole frame. A scene
  works better than one small subject in the middle.
- Keep text out of it if you use the live mirrored view.
- No transparency. Use a solid background.
- Bold, high contrast looks best.

Put your art in the `assets/` folder. Everything in there except `doom_panel.mp4` stays out of Git (see `.gitignore`),
so your own art and footage stay on your machine.

## Recording it

I record the live window with OBS (a Window Capture source). `--record` also works but has no
sound.

## Tips

- Light your hands from the front. Backlit or very dark hands are the most common reason
  tracking gets flaky.
- Keep both hands fully in the picture for the panel.
- The "L" is the fussy gesture. Turn on `--debug`: if a hand says `-` instead of `L`, curl the
  middle, ring and pinky fingers a bit more, and open the thumb and index wider.
- If a gesture is too picky or too loose for your camera, the numbers to nudge are at the top
  of `hand_fx/gestures.py`.

## Troubleshooting

- **Camera won't open:** run `--list-cameras`, then use `--camera N`. On a Mac, allow your
  terminal app under System Settings > Privacy & Security > Camera.
- **"externally-managed-environment" when installing:** make the virtual environment first,
  like in the setup steps.
- **The model download fails:** download it yourself and put it at
  `hand_fx/models/hand_landmarker.task`. The error message prints the exact command. You can also
  pass any copy with `--model path/to/hand_landmarker.task`.
- **Slow or choppy:** close other heavy apps, or try `--width 960 --height 540`.
- **Windows:** use `python` instead of `python3` if `python3` isn't found.

## How it's put together

```
doom_fx/
├── hand_fx/
│   ├── hand_fx.py     start here: options, webcam and video loops, ties it all together
│   ├── tracker.py     finds the hands (MediaPipe), downloads the model, smooths the points
│   ├── gestures.py    open palm, "L" pose, hand size (the thresholds live here)
│   ├── effects.py     the circles and the panel, all drawn with OpenCV
│   └── smoothing.py   two small smoothing helpers
├── assets/            doom_panel.mp4 (the default clip), and a place for your own art
├── requirements.txt
├── LICENSE
└── README.md
```

Want a new gesture? Add a function in `gestures.py`, then use it in `Scene.process` in
`hand_fx.py`. Want a different effect on the palm? `PalmCircles` in `effects.py` is the one to
change.


## Credits

Hand tracking by [MediaPipe](https://github.com/google-ai-edge/mediapipe), 
video by [Runway](https://github.com/runwayml). 
Made by Anusha ([@theunscratchedstories](https://www.instagram.com/theunscratchedstories/)).


