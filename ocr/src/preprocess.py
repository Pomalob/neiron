"""Предобработка кадра маркировки: маска служебной подписи, оценка угла
текста, выравнивание и поиск текстовых строк.

Маркировка — светлые точки/штрихи на тёмном металле, поэтому основной
признак — верхнечастотные светлые пятна (black-hat). Угол оценивается по
концентрации этих пятен в строки: при правильном повороте точки одной
строки собираются в узкую горизонтальную полосу.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

# служебная подпись камеры в левом верхнем углу: «ГД42» и время
CAMERA_BOX = (0, 0, 230, 70)


def load_gray(path: str) -> np.ndarray:
    """Чтение без проблем с кириллицей в пути (cv2.imread на Windows падает)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("L"), dtype=np.uint8)


def mask_camera(gray: np.ndarray) -> np.ndarray:
    out = gray.copy()
    x0, y0, x1, y1 = CAMERA_BOX
    h, w = out.shape[:2]
    out[: min(y1, h), : min(x1, w)] = int(np.median(out))
    return out


def dot_mask(gray: np.ndarray, k: int = 15, q: float = 98.0) -> np.ndarray:
    """Светлые компактные пятна (точки/штрихи маркировки).

    Локальный контраст (CLAHE) обязателен: маркировка в верхней части кадра
    заметно темнее, чем блики на металле внизу.
    """
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    eq = clahe.apply(gray)
    se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    th = cv2.morphologyEx(eq, cv2.MORPH_TOPHAT, se)
    th = cv2.GaussianBlur(th, (3, 3), 0)
    thr = max(8.0, float(np.percentile(th, q)))
    mask = (th >= thr).astype(np.uint8)
    # соединяем точки в штрихи, чтобы строка стала плотной
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    return mask


def _rotate(gray: np.ndarray, angle: float) -> np.ndarray:
    h, w = gray.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    return cv2.warpAffine(gray, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=0)


def line_score(mask: np.ndarray) -> float:
    """Насколько сильно пиксели концентрируются в немногие строки."""
    rows = mask.sum(axis=1).astype(np.float64)
    rows = rows[rows > 0]
    if rows.size < 10:
        return 0.0
    # доля энергии в лучших 5 % строк: у горизонтальной строки она высокая
    k = max(1, int(rows.size * 0.05))
    return float(np.sort(rows)[-k:].sum() / (rows.sum() + 1e-9))


def estimate_angle(gray: np.ndarray, step: float = 2.0) -> tuple[float, float]:
    """Угол (градусы, cv2: против часовой) и качество выравнивания."""
    small = cv2.resize(gray, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    mask = dot_mask(small, k=7)
    best_angle, best_score = 0.0, -1.0
    for angle in np.arange(-92.0, 92.0 + 1e-9, step):
        score = line_score(_rotate(mask, float(angle)))
        if score > best_score:
            best_angle, best_score = float(angle), score
    return best_angle, best_score


def deskew(gray: np.ndarray, angle: float) -> np.ndarray:
    return _rotate(gray, angle)


def band_profile(gray: np.ndarray) -> np.ndarray:
    mask = dot_mask(gray)
    prof = mask.sum(axis=1).astype(np.float32)
    return cv2.GaussianBlur(prof.reshape(-1, 1), (1, 9), 0).ravel()


def find_bands(gray: np.ndarray, min_height: int = 14, max_height: int = 110) -> list[tuple[int, int]]:
    """Горизонтальные полосы с текстом: (y0, y1)."""
    mask = dot_mask(gray)
    prof = mask.sum(axis=1).astype(np.float32)
    prof = cv2.GaussianBlur(prof.reshape(-1, 1), (1, 9), 0).ravel()
    if prof.max() <= 0:
        return []
    thr = float(prof.mean() + 0.6 * prof.std())
    hot = prof >= thr
    bands = []
    y, n = 0, len(hot)
    while y < n:
        if not hot[y]:
            y += 1
            continue
        y0 = y
        while y < n and hot[y]:
            y += 1
        y1 = y
        if min_height <= y1 - y0 <= max_height:
            bands.append((y0, y1))
    # склеиваем близкие полосы (точки одной строки могут разрываться)
    merged: list[tuple[int, int]] = []
    for b in bands:
        if merged and b[0] - merged[-1][1] < 10:
            merged[-1] = (merged[-1][0], b[1])
        else:
            merged.append(b)
    # полоса должна быть широкой: строка текста, а не блик
    out = []
    for y0, y1 in merged:
        if not (min_height <= y1 - y0 <= max_height):
            continue
        cols = np.where(mask[y0:y1].sum(axis=0) > 0)[0]
        if cols.size and cols[-1] - cols[0] > 150:
            out.append((y0, y1))
    return out


def crop_band(gray: np.ndarray, band: tuple[int, int], pad: int = 10) -> np.ndarray:
    h, w = gray.shape[:2]
    y0 = max(0, band[0] - pad)
    y1 = min(h, band[1] + pad)
    return gray[y0:y1, :]


def upscale(gray: np.ndarray, factor: float = 2.0) -> np.ndarray:
    return cv2.resize(gray, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)


def enhance(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    return clahe.apply(gray)
