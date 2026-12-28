"""Learn stationary red clutter only during explicit empty-table sampling."""
import cv2 as cv
import numpy as np


def observe(frame):
    small = cv.resize(frame, (960, 540), interpolation=cv.INTER_NEAREST)
    b,g,r = cv.split(small)
    red = cv.subtract(r, cv.max(b,g))
    # Include dim red paint which can cross the lamp threshold with exposure.
    peaks = np.where((red >= 25) & (r >= 85), r, 0).astype(np.uint8)
    return cv.dilate(peaks, cv.getStructuringElement(cv.MORPH_ELLIPSE,(11,11)))


def learn(samples):
    if len(samples) != 8:
        raise ValueError("侧视采样不足，请重新学习")
    stack = np.stack(samples)
    peak = stack.max(axis=0)
    peak[np.count_nonzero(stack,axis=0) < 5] = 0
    if np.count_nonzero(peak) > peak.size * .30:
        raise ValueError("侧视红色背景过大，请调整机位后重新学习")
    return peak
