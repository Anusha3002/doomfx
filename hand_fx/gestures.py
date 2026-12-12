"""and here we are turning hand landmarks into "what is this hand doing".

MediaPipe gives 21 points per hand. The ones we care about:
    0 wrist       4 thumb tip      8 index tip
    5, 9, 13, 17  the knuckles at the base of index / middle / ring / pinky
    6, 10, 14, 18 the middle joint of those four fingers
Every function here takes `lm`, a (21, 2) array of pixel coordinates.

If a gesture feels too picky or too loose on your camera, the numbers at the top are
the ones to nudge.
"""
import numpy as np

# and this is for how much farther from the wrist a fingertip has to be than its middle joint, to count as "straight"
FINGER_STRAIGHT = 1.12
# thumb tip to index tip distance, as a fraction of hand size, for the "L" pose
L_POSE_SPREAD = 0.75

WRIST, THUMB_TIP, INDEX_TIP = 0, 4, 8
_FINGER_TIPS = [8, 12, 16, 20]
_FINGER_MIDS = [6, 10, 14, 18]


def dist(a, b):
    return float(np.linalg.norm(a - b))


def hand_size(lm):
    """Wrist to middle knuckle. Handy as a ruler that grows when your hand gets closer."""
    return dist(lm[0], lm[9]) + 1e-6


def palm_center(lm):
    return lm[[0, 5, 9, 13, 17]].mean(axis=0)


def fingers_out(lm):
    """[index, middle, ring, pinky, thumb] -> True if that finger is stretched out."""
    wrist = lm[WRIST]
    out = [dist(lm[t], wrist) > dist(lm[m], wrist) * FINGER_STRAIGHT
           for t, m in zip(_FINGER_TIPS, _FINGER_MIDS)]
    # the thumb moves sideways, so it gets its own check
    thumb = (dist(lm[4], lm[17]) > dist(lm[3], lm[17]) * 1.05
             and dist(lm[4], lm[5]) > 0.45 * hand_size(lm))
    return out + [thumb]


def is_open_palm(lm):
    return all(fingers_out(lm))


def is_l_pose(lm):
    """thumb and index stretched apart, the other three fingers curled."""
    out = fingers_out(lm)
    spread = dist(lm[THUMB_TIP], lm[INDEX_TIP]) / hand_size(lm)
    return out[0] and out[4] and not any(out[1:4]) and spread > L_POSE_SPREAD


def pose_name(lm):
    if is_open_palm(lm):
        return "OPEN"
    if is_l_pose(lm):
        return "L"
    return "-"
