"""Dart Tahtasi (Dartboard Challenge) testleri icin paylasilan pytest fixture tanimlari."""
import cv2
import numpy as np
import pytest


def _make_synthetic_dartboard(width=640, height=480, cx=320, cy=240, board_r=150):
    """Testler icin esmerkezli sentetik dart tahtasi goruntusu uretir."""
    img = np.full((height, width, 3), 210, dtype=np.uint8)
    cv2.circle(img, (cx, cy), board_r, (20, 20, 20), -1)
    cv2.circle(img, (cx, cy), int(board_r * 0.75), (30, 30, 220), -1)
    cv2.circle(img, (cx, cy), int(board_r * 0.68), (200, 230, 240), -1)
    cv2.circle(img, (cx, cy), int(board_r * 0.48), (40, 150, 20), -1)
    cv2.circle(img, (cx, cy), int(board_r * 0.42), (30, 30, 35), -1)
    cv2.circle(img, (cx, cy), max(6, int(board_r * 0.14)), (40, 170, 25), -1)
    cv2.circle(img, (cx, cy), max(4, int(board_r * 0.067)), (20, 20, 240), -1)
    return img


@pytest.fixture
def make_dartboard():
    """Sentetik dart tahtasi goruntu ureteci dondurur."""
    return _make_synthetic_dartboard
