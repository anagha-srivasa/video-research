"""Local, image-only measurements at an object's last detector-supported footprint."""
from __future__ import annotations

import numpy as np


def candidate_boxes(anchor, image_wh):
    """Three equal-size native-pixel patches along the longer box axis; includes 1px halo."""
    width, height = image_wh
    x, y, right, bottom = map(float, anchor)
    if not (0 <= x < right <= width and 0 <= y < bottom <= height):
        raise ValueError(f'invalid anchor {anchor} in {image_wh}')
    w, h = right - x, bottom - y
    side = min(26, max(3, int(min(max(w, h) / 3, min(w, h)))))
    boxes = []
    for fraction in (1/6, 1/2, 5/6):
        cx = x + w * (fraction if w >= h else 0.5)
        cy = y + h * (0.5 if w >= h else fraction)
        left = min(max(0, round(cx - side / 2)), width - side)
        top = min(max(0, round(cy - side / 2)), height - side)
        boxes.append((left, top, left + side, top + side))
    return boxes


def texture(patch):
    diffs = [np.abs(np.diff(patch, axis=axis)).mean() for axis in (0, 1)]
    return float(np.mean(diffs))


def residual(envelope, template):
    """Equal registration and bounded illumination correction for every reference."""
    height, width = template.shape
    offsets = ((1, 1), (0, 1), (2, 1), (1, 0), (1, 2))
    best = (float('inf'), 0.0)
    for y, x in offsets:
        diff = envelope[y:y + height, x:x + width] - template
        bias = np.clip(diff.mean(), -12, 12)
        error = np.abs(diff - bias)
        score = float(np.minimum(error, 40).mean())
        if score < best[0]:
            best = (score, float((error <= 8).mean()))
    return best


def overlaps(box, occupied):
    x0, y0, x1, y1 = box
    return any(x1 + 2 > a and x0 - 2 < c and y1 + 2 > b and y0 - 2 < d
               for a, b, c, d in occupied)


def freeze_memory(samples, anchor, birth_frame, anchor_frame, fps):
    """Build an empirical pre-birth memory. Detector-clear history is an observability proxy."""
    if not (0 <= birth_frame <= anchor_frame):
        raise ValueError('invalid temporal ordering')
    if any(f >= birth_frame for f, _ in samples):
        raise ValueError('memory includes a frame at or after birth')
    memory = dict(history_known=False, history_reason='insufficient_detector_clear_history',
                  history_samples=len(samples), history_age_s=None, history_stability=None,
                  history_first_frame=None, history_last_frame=None, anchor_bg_contrast=None)
    if samples:
        first, last = samples[0][0], samples[-1][0]
        memory.update(history_first_frame=first, history_last_frame=last,
                      history_age_s=(anchor_frame-last)/fps)
    if len(samples) < 5 or samples[-1][0] - samples[0][0] < 2*fps:
        return memory, None
    bank = np.stack([p[1:-1, 1:-1] for _, p in samples])
    template = np.median(bank, axis=0).astype(np.float32)
    stability = float(np.median(np.abs(bank - template).mean(axis=(1, 2))))
    contrast, _ = residual(anchor, template)
    memory.update(history_stability=stability, anchor_bg_contrast=contrast)
    if stability > 10:
        memory.update(history_reason='unstable_pre_birth_history')
    elif contrast <= max(4.0, 2*stability):
        memory.update(history_reason='no_demonstrated_occupancy_change')
    else:
        memory.update(history_known=True, history_reason='stable_history_changed_at_anchor')
    return memory, template if memory['history_known'] else None
