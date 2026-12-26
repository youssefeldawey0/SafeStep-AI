"""SafeStep AI — five digital image processing techniques.

Manual: Lab 4, 5, 6, 7 and 9 formulas and OpenCV equivalents.
Only user-selected manual enhancement is applied.

Input/output: uint8 BGR (OpenCV), same height and width; the edge map is a separate
grayscale map. No model or network access is required.
"""

import cv2
import numpy as np


# ============================================================
# Utilities
# ============================================================

def to_uint8(image):
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def get_kernel_size(strength):
    return 3 if strength < 0.35 else 5 if strength < 0.75 else 7


def _strength(value):
    return float(np.clip(value, 0, 1))


def _as_bgr(image):
    if image is None or not isinstance(image, np.ndarray) or image.size == 0:
        raise ValueError("Invalid image")
    if image.dtype != np.uint8:
        raise ValueError("Expected uint8 image with values 0 to 255")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 1:
        return cv2.cvtColor(image[:, :, 0], cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected grayscale, BGR or BGRA image")
    return image


def _gray(image):
    return cv2.cvtColor(_as_bgr(image), cv2.COLOR_BGR2GRAY)


def _luminance(image):
    # Work on luminance to avoid equalizing each color channel separately.
    return _gray(image).astype(np.float32)


def _split_luma(image):
    ycc = cv2.cvtColor(_as_bgr(image), cv2.COLOR_BGR2YCrCb)
    return ycc[:, :, 0].astype(np.float32), ycc


def _merge_luma(y, ycc):
    ycc = ycc.copy()
    ycc[:, :, 0] = to_uint8(y)
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


def _blend(a, b, weight):
    weight = _strength(weight)
    return cv2.addWeighted(a, 1 - weight, b, weight, 0)


def local_statistics(image, kernel_size):
    f = image.astype(np.float32)
    mean = cv2.blur(f, (kernel_size, kernel_size))
    variance = cv2.blur(f * f, (kernel_size, kernel_size)) - mean * mean
    return mean, np.maximum(variance, 0)


# ============================================================
# MANUAL MODE
# 1. DENOISING — straightforward course filters
# ============================================================

def median_filter(image, strength=0.5):
    # Impulse noise: replace pixel with the median of its neighborhood.
    return cv2.medianBlur(image, get_kernel_size(strength))


def mean_filter(image, strength=0.5):
    # Lab 6: average all N*N neighbors (replicate padding).
    k = get_kernel_size(strength)
    return cv2.blur(image, (k, k), borderType=cv2.BORDER_REPLICATE)


def weighted_mean_filter(image, strength=0.5):
    # Lab 6: K10, exactly the weighted mask used in the notebook.
    kernel = np.array([[0, 1, 0],
                       [1, 4, 1],
                       [0, 1, 2]], dtype=np.float32) / 10.0
    filtered = cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REPLICATE)
    # At strength=1, output is exactly the lab filter.
    return _blend(image, filtered, strength)


def gaussian_filter(image, strength=0.5):
    # Lab 6: sigma=0 lets OpenCV choose sigma from kernel size.
    k = get_kernel_size(strength)
    return cv2.GaussianBlur(image, (k, k), 0, borderType=cv2.BORDER_REPLICATE)


def min_filter(image, strength=0.5):
    # Lab 6: minimum removes bright (salt) impulses.
    k = get_kernel_size(strength)
    kernel = np.ones((k, k), np.uint8)
    return cv2.erode(image, kernel, borderType=cv2.BORDER_REPLICATE)


def max_filter(image, strength=0.5):
    # Lab 6: maximum removes dark (pepper) impulses.
    k = get_kernel_size(strength)
    kernel = np.ones((k, k), np.uint8)
    return cv2.dilate(image, kernel, borderType=cv2.BORDER_REPLICATE)


def _noise_coefficient(image, kernel_size=7):
    # Estimate the speckle coefficient using relatively homogeneous windows.
    mean, variance = local_statistics(image, kernel_size)
    cv = np.sqrt(variance) / np.maximum(mean, 8)
    valid = (mean > 12) & (mean < 243)
    samples = cv[valid]
    return float(np.clip(np.percentile(samples, 30), 0.015, 0.55)) if samples.size else 0.05


def lee_filter(image, strength=0.5):
    # Lee: output = local_mean + W * (pixel - local_mean)
    # W = max(0, 1 - noise_CV^2 / local_CV^2).
    f = image.astype(np.float32)
    mean, var = local_statistics(f, get_kernel_size(strength))
    ci2 = var / (mean * mean + 1e-6)
    cu2 = (_noise_coefficient(image) * (0.8 + 0.8 * strength)) ** 2
    w = np.clip(1 - cu2 / (ci2 + 1e-6), 0, 1)
    return to_uint8(mean + w * (f - mean))


def kuan_filter(image, strength=0.5):
    # Kuan: Lee-like weight divided by (1 + noise_CV^2).
    f = image.astype(np.float32)
    mean, var = local_statistics(f, get_kernel_size(strength))
    ci2 = var / (mean * mean + 1e-6)
    cu2 = (_noise_coefficient(image) * (0.8 + 0.8 * strength)) ** 2
    w = np.clip((1 - cu2 / (ci2 + 1e-6)) / (1 + cu2), 0, 1)
    return to_uint8(mean + w * (f - mean))


def frost_filter(image, strength=0.5):
    # Frost: nearby pixels receive exponential weights.
    # Faster decay in high-variance areas preserves edges.
    f = image.astype(np.float32)
    k = get_kernel_size(strength)
    r = k // 2
    mean, var = local_statistics(f, k)
    ci2 = var / (mean * mean + 1e-6)
    damping = (8 - 5 * strength) * ci2
    padded = cv2.copyMakeBorder(f, r, r, r, r, cv2.BORDER_REFLECT)
    h, w = f.shape[:2]
    sums = np.zeros_like(f)
    weights = np.zeros_like(f)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            weight = np.exp(-damping * np.hypot(dx, dy))
            neighbor = padded[r + dy:r + dy + h, r + dx:r + dx + w]
            sums += weight * neighbor
            weights += weight
    return to_uint8(sums / (weights + 1e-6))


def bilateral_filter(image, strength=0.5):
    # Optional edge-preserving filter.
    return cv2.bilateralFilter(image, 7, 12 + 40 * strength, 3 + 4 * strength)


def nlmeans_filter(image, strength=0.5):
    # Optional non-local means: average similar patches, not just neighbors.
    sigma = _robust_noise_sigma(_gray(image))
    h = float(np.clip(sigma * (0.7 + 0.85 * strength), 2, 32))
    return cv2.fastNlMeansDenoisingColored(image, None, h, h, 7, 15)


def denoise_image(image, method="median", strength=0.5):
    filters = {
        "median": median_filter, "mean": mean_filter,
        "weighted_mean": weighted_mean_filter, "gaussian": gaussian_filter,
        "min": min_filter, "max": max_filter, "lee": lee_filter,
        "kuan": kuan_filter, "frost": frost_filter,
        "bilateral": bilateral_filter, "nlmeans": nlmeans_filter,
    }
    strength = _strength(strength)
    if method == "none" or strength == 0:
        return image.copy()
    if method not in filters:
        raise ValueError(f"Unknown denoising method: {method}")
    return filters[method](image, strength)


# ============================================================
# 2. BRIGHTNESS — additive and multiplication
# ============================================================

def enhance_brightness(image, strength=0.5, method="additive",
                       direction="increase"):
    strength = _strength(strength)
    if method == "none" or strength == 0:
        return image.copy()
    y, ycc = _split_luma(image)
    increase = direction == "increase"
    if method == "additive":
        # g(x,y) = f(x,y) + b
        b = 65 * strength
        result = y + b if increase else y - b
    elif method == "multiplication":
        # g(x,y) = a * f(x,y)
        a = 1 + 0.8 * strength if increase else 1 - 0.65 * strength
        result = a * y
    elif method == "gamma":
        gamma = 1 - 0.65 * strength if increase else 1 + strength
        result = 255 * (y / 255) ** gamma
    else:
        raise ValueError(f"Unknown brightness method: {method}")
    return _merge_luma(result, ycc)


# ============================================================
# 3. CONTRAST — histogram equalization, stretching and gain
# ============================================================

def contrast_stretch(gray, levels=256):
    # Lab 4: round((L-1)*(r-rmin)/(rmax-rmin)).
    f = gray.astype(np.float64)
    rmin, rmax = f.min(), f.max()
    if rmax == rmin:
        return f.copy()
    return np.floor((levels - 1) * (f - rmin) / (rmax - rmin) + 0.5)


def my_histogram(gray, levels=256):
    # Lab 5: H(k) counts pixels of level k.
    # bincount is the vectorized equivalent of hist[pixel] += 1.
    return np.bincount(gray.astype(np.int64).ravel(), minlength=levels)


def my_equalize(gray, levels=256):
    # Lab 5: histogram -> PDF -> CDF -> mapping -> output.
    hist = my_histogram(gray, levels)
    pdf = hist / gray.size
    cdf = np.cumsum(pdf)
    mapping = np.floor((levels - 1) * cdf + 0.5).astype(np.int32)
    return mapping[gray.astype(np.int64)]


def equalize_fullscale(gray, levels=256):
    # Lab 5, slide 18: cumulative count Q, then stretch those counts.
    hist = my_histogram(gray, levels)
    Q = np.cumsum(hist)
    intermediate = Q[gray.astype(np.int64)]
    if intermediate.min() == intermediate.max():
        return gray.copy()
    return contrast_stretch(intermediate, levels)


def enhance_contrast(image, method="equalize", strength=0.5):
    strength = _strength(strength)
    if method == "none" or strength == 0:
        return image.copy()

    # The labs use grayscale images. Use Y (brightness channel) on color
    # images instead, then put the color channels back for the AI models.
    y, ycc = _split_luma(image)
    gray = to_uint8(y)
    if gray.max() == gray.min():
        return image.copy()

    if method == "equalize":
        target = my_equalize(gray)
    elif method == "equalize_fullscale":
        target = equalize_fullscale(gray)
    elif method == "equalize_opencv":
        target = cv2.equalizeHist(gray)
    elif method == "stretch":
        target = contrast_stretch(gray)
    elif method == "multiplication":
        # Expand intensity differences around midpoint 128.
        target = 128 + 2 * (y - 128)
    elif method == "clahe":
        target = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    else:
        raise ValueError(f"Unknown contrast method: {method}")

    # strength=1 gives the full lab result, lower strengths blend gently.
    return _merge_luma((1 - strength) * y + strength * target, ycc)


# ============================================================
# 4. SHARPENING — unsharp mask and Laplacian
# ============================================================

def frequency_highpass(gray, cutoff=35):
    # Lab 9: FFT -> shift -> Gaussian HPF -> inverse FFT.
    # Reflection padding reduces artifacts at the borders.
    pad = 64
    padded = np.pad(gray.astype(np.float32), pad, mode="reflect")
    F = np.fft.fftshift(np.fft.fft2(padded))
    rows, cols = padded.shape
    y, x = np.ogrid[:rows, :cols]
    D = np.hypot(y - rows // 2, x - cols // 2)
    # 35 bins in a 640-pixel padded image, scaled for other resolutions.
    cutoff = max(1.0, cutoff * min(rows, cols) / 640)
    LPF = np.exp(-D ** 2 / (2 * cutoff ** 2))
    HPF = 1 - LPF
    details = np.fft.ifft2(np.fft.ifftshift(F * HPF)).real
    return details[pad:-pad, pad:-pad]


def sharpen_image(image, method="unsharp", strength=0.5, radius=1.6,
                  detail_threshold=0):
    strength = _strength(strength)
    if method == "none" or strength == 0:
        return image.copy()
    y, ycc = _split_luma(image)
    if method in ("unsharp", "high_boost"):
        # Unsharp mask: mask = original - blurred.
        blurred = cv2.GaussianBlur(y, (5, 5), max(0.3, float(radius)))
        mask = y - blurred
        gain = (2.0 if method == "unsharp" else 3.0) * strength
    elif method == "laplacian":
        # g = f - k*Laplacian(f); signed response, no premature clipping.
        kernel = np.array([[0, 1, 0],
                           [1, -4, 1],
                           [0, 1, 0]], dtype=np.float32)
        mask = -cv2.filter2D(y, -1, kernel, borderType=cv2.BORDER_REPLICATE)
        gain = 0.55 * strength
    elif method == "frequency_highpass":
        # Lab 9: add signed high-frequency details to the original.
        mask = frequency_highpass(y)
        gain = 2.0 * strength
    else:
        raise ValueError(f"Unknown sharpening method: {method}")
    if detail_threshold > 0:
        mask = np.where(np.abs(mask) >= detail_threshold, mask, 0)
    # g = f + k*mask; clip only the final image.
    return _merge_luma(y + gain * mask, ycc)


# ============================================================
# 5. EDGE DETECTION — Canny
# ============================================================

def _thresholds(low, high):
    low = int(np.clip(low, 0, 254))
    return low, int(np.clip(high, low + 1, 255))


def manual_edge_detection(image, method="canny", low=50, high=150,
                          threshold=100):
    # Lab 7: edges are a separate grayscale map, not a model input.
    gray = _gray(image)
    if method == "canny":
        # Same ready-made Canny example as the lab.
        blurred = cv2.GaussianBlur(gray, (5, 5), 1.4)
        low, high = _thresholds(low, high)
        return cv2.Canny(blurred, low, high, L2gradient=True)

    if method == "sobel":
        Kx = np.array([[-1, 0, 1],
                       [-2, 0, 2],
                       [-1, 0, 1]], dtype=np.float32)
        Ky = Kx.T
    elif method == "prewitt":
        Kx = np.array([[-1, 0, 1],
                       [-1, 0, 1],
                       [-1, 0, 1]], dtype=np.float32)
        Ky = Kx.T
    elif method == "roberts":
        Kx = np.array([[1, 0], [0, -1]], dtype=np.float32)
        Ky = np.array([[0, 1], [-1, 0]], dtype=np.float32)
    else:
        raise ValueError(f"Unknown edge detection method: {method}")

    # Lab 7: Gx, Gy -> magnitude -> threshold.
    Gx = cv2.filter2D(gray.astype(np.float32), -1, Kx,
                      borderType=cv2.BORDER_REPLICATE)
    Gy = cv2.filter2D(gray.astype(np.float32), -1, Ky,
                      borderType=cv2.BORDER_REPLICATE)
    G = np.sqrt(Gx ** 2 + Gy ** 2)
    return (G >= threshold).astype(np.uint8) * 255


# ============================================================
# IMAGE QUALITY MEASUREMENT (not enhancement)
# ============================================================

def _robust_noise_sigma(gray):
    """Approximate additive noise level from mostly smooth image blocks."""
    g = np.asarray(gray, dtype=np.float32)
    if g.ndim == 3:
        g = _luminance(g)
    if min(g.shape) < 9:
        return 0.0
    kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32) / 6
    response = np.abs(cv2.filter2D(g, -1, kernel))
    local = cv2.blur(response, (9, 9)) * np.sqrt(np.pi / 2)
    # Lower percentile resists contamination from real edges and texture.
    return float(np.percentile(local[4:-4, 4:-4], 20))


# ============================================================
# Histogram and quality metrics
# ============================================================

def calculate_histogram(image):
    return cv2.calcHist([_gray(image)], [0], None, [256], [0, 256]).ravel()


def calculate_entropy(gray):
    counts = calculate_histogram(gray)
    p = counts[counts > 0] / max(float(counts.sum()), 1)
    return float(-np.sum(p * np.log2(p)))


def image_metrics(image):
    gray = _gray(image)
    # Same measurements as the previous dashboard, only for display.
    g = gray.astype(np.float32)
    smooth = cv2.GaussianBlur(g, (0, 0), 1.0)
    gradient = cv2.magnitude(cv2.Sobel(smooth, -1, 1, 0) / 8,
                             cv2.Sobel(smooth, -1, 0, 1) / 8)
    return {
        "Brightness": float(gray.mean()),
        "Contrast": float(gray.std()),
        "Sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "Estimated noise": _robust_noise_sigma(g),
        "Entropy": calculate_entropy(gray),
        "Smoothed edge strength": float(np.mean(gradient)),
        "Clipped pixels (%)": float(np.mean((g <= 3) | (g >= 252))) * 100,
    }


def save_stage(stages, name, before, after):
    stages[name] = {"before": before.copy(), "after": after.copy()}


# ============================================================
# MAIN PIPELINE — five user-selected techniques
# ============================================================

def enhance_image(image, denoise="none", contrast="none",
                  sharpen="none", strength=0.5, brightness="additive",
                  brightness_direction="increase", noise_type="all",
                  canny_low=50, canny_high=150, denoise_strength=None,
                  brightness_strength=None, contrast_strength=None,
                  sharpen_strength=None, sharpen_radius=1.6,
                  detail_threshold=0, edge_method="canny", edge_threshold=100):
    original = _as_bgr(image).copy()

    # The main strength slider controls all four enhancement techniques.
    # An explicit individual strength can optionally override it.
    strength = _strength(strength)
    ds, bs, cs, ss = [
        strength if value is None else _strength(value)
        for value in (denoise_strength, brightness_strength,
                      contrast_strength, sharpen_strength)
    ]

    # 1. Denoising
    denoised = denoise_image(original, denoise, ds)

    # 2. Brightness enhancement
    brightened = enhance_brightness(denoised, bs, brightness,
                                    brightness_direction)

    # 3. Contrast enhancement
    contrasted = enhance_contrast(brightened, contrast, cs)

    # 4. Sharpening
    enhanced = sharpen_image(contrasted, sharpen, ss,
                             sharpen_radius, detail_threshold)

    # 5. Edge detection: the map is separate from the enhanced color image.
    canny_low, canny_high = _thresholds(canny_low, canny_high)
    edges = manual_edge_detection(enhanced, edge_method, canny_low,
                                  canny_high, edge_threshold)
    original_edges = manual_edge_detection(original, edge_method,
                                           canny_low, canny_high,
                                           edge_threshold)

    # Collect before/after images for the dashboard; no extra enhancement.
    stages, applied, methods = {}, [], {}
    steps = [
        ("denoise", "1. Denoising", denoise, original, denoised),
        ("brightness", "2. Brightness", brightness, denoised, brightened),
        ("contrast", "3. Contrast", contrast, brightened, contrasted),
        ("sharpen", "4. Sharpening", sharpen, contrasted, enhanced),
    ]
    for key, title, method, before, after in steps:
        changed = not np.array_equal(before, after)
        label = method if changed else "unchanged"
        save_stage(stages, f"{title} ({label})", before, after)
        methods[key] = method if changed else "none"
        if changed:
            applied.append(f"{title}: {method}")

    edge_name = edge_method.capitalize()
    save_stage(stages, f"5. {edge_name} edge detection", original_edges, edges)
    applied.append(f"{edge_name} Edge Detection")
    save_stage(stages, "Final enhancement", original, enhanced)

    report = {
        "before": image_metrics(original),
        "after": image_metrics(enhanced),
        "applied": applied,
        "noise_type": noise_type,  # only the user-selected filter group
        "denoise_method": methods["denoise"],
        "brightness_method": methods["brightness"],
        "contrast_method": methods["contrast"],
        "sharpen_method": methods["sharpen"],
        "canny_thresholds": (canny_low, canny_high),
        "edge_method": edge_method,
        "edge_threshold": edge_threshold,
    }
    return enhanced, edges, stages, report


def preprocess_image(image, **settings):
    """Optional wrapper for notebooks: returns the manual image and edge map."""
    enhanced, edges, _, _ = enhance_image(image, **settings)
    return enhanced, edges
