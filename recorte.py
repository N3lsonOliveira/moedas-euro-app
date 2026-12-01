"""Deteção e recorte da moeda + balanço de brancos (pré-processamento opcional da app).
Parâmetros: MARGEM (fração do raio acrescentada ao recorte), MIN_RAIO_REL (raio mínimo / lado menor)."""
import cv2
import numpy as np
from PIL import Image

MARGEM = 0.08
MIN_RAIO_REL = 0.06
MAX_LADO = 800


def detetar_circulo(rgb: np.ndarray):
    """Devolve (x, y, r) em píxeis da imagem original ou None. Hough sobre imagem reduzida."""
    h, w = rgb.shape[:2]
    s = min(1.0, MAX_LADO / max(h, w))
    small = cv2.resize(rgb, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY), (9, 9), 2)
    lado = min(small.shape[:2])
    c = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, dp=1.2, minDist=lado * 0.3, param1=100, param2=40,
                         minRadius=int(lado * MIN_RAIO_REL), maxRadius=int(lado * 0.5))
    if c is None:
        return None
    # escolhe o círculo cujo interior é mais saturado/diferente do fundo (a moeda, não sombras/reflexos)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    melhor, score = None, -1
    for x, y, r in c[0][:10]:
        m = np.zeros(g.shape, np.uint8); cv2.circle(m, (int(x), int(y)), int(r * 0.85), 255, -1)
        ring = np.zeros(g.shape, np.uint8); cv2.circle(ring, (int(x), int(y)), int(r * 1.6), 255, -1)
        cv2.circle(ring, (int(x), int(y)), int(r * 1.15), 0, -1)
        if ring.sum() == 0 or m.sum() == 0:
            continue
        sat_in = hsv[..., 1][m > 0].mean(); sat_out = hsv[..., 1][ring > 0].mean()
        sc = (sat_in - sat_out) + 0.01 * r
        if sc > score:
            melhor, score = (x, y, r), sc
    if melhor is None:
        return None
    x, y, r = melhor
    return x / s, y / s, r / s


def recortar(img: Image.Image):
    """Recorta um quadrado centrado na moeda (com margem). Devolve (imagem, detetada: bool)."""
    rgb = np.asarray(img.convert("RGB"))
    c = detetar_circulo(rgb)
    if c is None:
        return img.convert("RGB"), False
    x, y, r = c
    L = r * (1 + MARGEM)
    h, w = rgb.shape[:2]
    # quadrado de lado 2L, preenchido por reflexão se sair da imagem
    x0, y0, x1, y1 = int(x - L), int(y - L), int(x + L), int(y + L)
    pad = max(0, -x0, -y0, x1 - w, y1 - h)
    if pad:
        rgb = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REFLECT)
        x0 += pad; x1 += pad; y0 += pad; y1 += pad
    return Image.fromarray(rgb[y0:y1, x0:x1]), True


def balanco_brancos(img: Image.Image) -> Image.Image:
    """Gray-world suave: corrige dominante de cor da luz (ex.: amarelada) sem alterar o brilho médio."""
    a = np.asarray(img.convert("RGB")).astype("float32")
    m = a.reshape(-1, 3).mean(0)
    g = np.clip(m.mean() / np.maximum(m, 1e-3), 0.7, 1.4)
    return Image.fromarray(np.clip(a * g, 0, 255).astype("uint8"))
