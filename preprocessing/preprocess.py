import cv2
import numpy as np


# ==================================================
# Utility functions
# ==================================================

def to_uint8(image):
    return np.clip(image, 0, 255).astype(np.uint8)


def get_kernel_size(strength):
    if strength < 0.35:
        return 3
    elif strength < 0.75:
        return 5
    return 7


# ==================================================
# Image quality metrics
# ==================================================

def calculate_entropy(gray):

    hist = cv2.calcHist(
        [gray], [0], None, [256], [0, 256]
    ).ravel()

    probabilities = hist / max(hist.sum(), 1)
    probabilities = probabilities[probabilities > 0]

    return float(
        -np.sum(probabilities * np.log2(probabilities))
    )


def image_metrics(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    smooth = cv2.medianBlur(gray, 3)

    residual = (
        gray.astype(np.float32)
        - smooth.astype(np.float32)
    )

    return {
        "Brightness": float(np.mean(gray)),
        "Contrast": float(np.std(gray)),
        "Sharpness": float(
            cv2.Laplacian(gray, cv2.CV_64F).var()
        ),
        "Estimated noise": float(
            np.median(np.abs(residual)) / 0.6745
        ),
        "Entropy": calculate_entropy(gray)
    }


# ==================================================
# Automatic noise estimation
# ==================================================

def impulse_mask(image):
    median = cv2.medianBlur(image, 3)
    delta = image.astype(np.int16) - median.astype(np.int16)
    # Detect isolated bright/dark impulses in color channels, including JPEG-softened dots.
    bright = (image >= 220) & (delta >= 40)
    dark = (image <= 35) & (delta <= -40)
    # Softened impulses can be far from 0/255 after resizing.
    smooth = cv2.GaussianBlur(median, (5, 5), 0)
    flat = np.abs(median.astype(np.int16) - smooth.astype(np.int16)) < 12
    return bright | dark | ((np.abs(delta) > 25) & flat)


def adaptive_impulse_filter(image, strength):
    result = image.copy()
    for _ in range(2 if strength >= .35 else 1):
        mask = impulse_mask(result)
        median = cv2.medianBlur(result, 3)
        result[mask] = median[mask]
    return result


def estimate_noise_type(image):

    if np.mean(np.any(impulse_mask(image), axis=2)) > 0.008:
        return "impulse"

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    ).astype(np.float32)

    median = cv2.medianBlur(
        gray.astype(np.uint8), 3
    ).astype(np.float32)

    residual = gray - median

    extreme_pixels = (
        (gray <= 5) | (gray >= 250)
    )

    isolated_pixels = (
        np.abs(residual) > 45
    )

    impulse_ratio = np.mean(
        extreme_pixels & isolated_pixels
    )

    noise_sigma = (
        np.median(np.abs(residual)) / 0.6745
    )

    if impulse_ratio > 0.005:
        return "impulse"

    if noise_sigma < 1.5:
        return "none"

    # Estimate signal-dependent noise
    local_mean = cv2.blur(gray, (7, 7))

    local_variance = np.maximum(
        cv2.blur(gray ** 2, (7, 7))
        - local_mean ** 2,
        0
    )

    local_std = np.sqrt(local_variance)

    # Use relatively smooth regions
    gradient = np.abs(
        cv2.Laplacian(gray, cv2.CV_32F)
    )

    mask = (
        (gradient < np.percentile(gradient, 50))
        & (local_mean > 15)
        & (local_mean < 240)
    )

    means = local_mean[mask]
    deviations = local_std[mask]

    if (
        means.size > 100
        and np.std(means) > 5
        and np.std(deviations) > 0.1
    ):

        correlation = np.corrcoef(
            means, deviations
        )[0, 1]

        if np.isfinite(correlation) and correlation > 0.6:
            return "speckle"

    return "gaussian"


# ==================================================
# 1. Median Filter - Impulse Noise
# ==================================================

def median_filter(image, strength=0.5):

    k = get_kernel_size(strength)

    return cv2.medianBlur(image, k)


# ==================================================
# 2. Weighted Mean Filter - Gaussian Noise
# ==================================================

def weighted_mean_filter(image, strength=0.5):

    kernel = np.array([
        [1, 2, 1],
        [2, 4, 2],
        [1, 2, 1]
    ], dtype=np.float32)

    kernel /= kernel.sum()

    filtered = cv2.filter2D(
        image, -1, kernel
    )

    if strength > 0.75:
        filtered = cv2.filter2D(
            filtered, -1, kernel
        )

    return filtered


# ==================================================
# 3. Gaussian Filter - Gaussian Noise
# ==================================================

def gaussian_filter(image, strength=0.5):

    k = get_kernel_size(strength)

    sigma = 0.5 + 1.5 * strength

    return cv2.GaussianBlur(
        image, (k, k), sigma
    )


# ==================================================
# Local statistics for speckle filters
# ==================================================

def local_statistics(image, kernel_size):

    image = image.astype(np.float32)

    mean = cv2.blur(
        image, (kernel_size, kernel_size)
    )

    mean_square = cv2.blur(
        image ** 2,
        (kernel_size, kernel_size)
    )

    variance = np.maximum(
        mean_square - mean ** 2,
        0
    )

    return mean, variance


# ==================================================
# 4. Lee Filter - Speckle Noise
# ==================================================

def lee_filter(image, strength=0.5):

    image_float = image.astype(np.float32)

    k = get_kernel_size(strength)

    mean, variance = local_statistics(
        image_float, k
    )

    noise_cv = 0.05 + 0.25 * strength

    noise_variance = (
        noise_cv ** 2 * mean ** 2
    )

    weight = np.clip(
        (variance - noise_variance)
        / (variance + 1e-6),
        0, 1
    )

    filtered = (
        mean + weight * (image_float - mean)
    )

    return to_uint8(filtered)


# ==================================================
# 5. Kuan Filter - Speckle Noise
# ==================================================

def kuan_filter(image, strength=0.5):

    image_float = image.astype(np.float32)

    k = get_kernel_size(strength)

    mean, variance = local_statistics(
        image_float, k
    )

    ci_squared = variance / (
        mean ** 2 + 1e-6
    )

    cu_squared = (
        0.05 + 0.25 * strength
    ) ** 2

    weight = (
        1 - cu_squared / (ci_squared + 1e-6)
    ) / (1 + cu_squared)

    weight = np.clip(weight, 0, 1)

    filtered = (
        mean + weight * (image_float - mean)
    )

    return to_uint8(filtered)


# ==================================================
# 6. Frost Filter - Speckle Noise
# ==================================================

def frost_filter(image, strength=0.5):

    image_float = image.astype(np.float32)

    k = get_kernel_size(strength)
    radius = k // 2

    mean, variance = local_statistics(
        image_float, k
    )

    coefficient = variance / (
        mean ** 2 + 1e-6
    )

    damping = 2.0 / max(strength, 0.05)

    padded = cv2.copyMakeBorder(
        image_float,
        radius, radius,
        radius, radius,
        cv2.BORDER_REFLECT
    )

    h, w = image.shape[:2]

    weighted_sum = np.zeros_like(image_float)
    weight_sum = np.zeros_like(image_float)

    for dy in range(-radius, radius + 1):

        for dx in range(-radius, radius + 1):

            distance = np.sqrt(dx ** 2 + dy ** 2)

            weight = np.exp(
                -damping * coefficient * distance
            )

            neighbor = padded[
                radius + dy:radius + dy + h,
                radius + dx:radius + dx + w
            ]

            weighted_sum += weight * neighbor
            weight_sum += weight

    filtered = weighted_sum / (
        weight_sum + 1e-6
    )

    return to_uint8(filtered)


# ==================================================
# Additional existing denoising methods
# ==================================================

def bilateral_filter(image, strength=0.5):

    return cv2.bilateralFilter(
        image,
        9,
        25 + 75 * strength,
        25 + 75 * strength
    )


def nlmeans_filter(image, strength=0.5):

    h = 3 + 12 * strength

    return cv2.fastNlMeansDenoisingColored(
        image, None, h, h, 7, 21
    )


# ==================================================
# Main denoising function
# ==================================================

def denoise_image(image, method="median", strength=0.5):

    if method == "none" or strength <= 0:
        return image.copy()

    methods = {
        "median": median_filter,
        "weighted_mean": weighted_mean_filter,
        "gaussian": gaussian_filter,
        "lee": lee_filter,
        "kuan": kuan_filter,
        "frost": frost_filter,
        "bilateral": bilateral_filter,
        "nlmeans": nlmeans_filter
    }

    if method not in methods:
        return image.copy()

    return methods[method](image, strength)


# ==================================================
# 7. Brightness Enhancement
# Additive and Multiplication
# ==================================================

def enhance_brightness(
    image,
    strength=0.5,
    method="additive",
    direction="increase"
):

    if method == "none" or strength <= 0:
        return image.copy()

    # Work on luminance to preserve colors
    ycrcb = cv2.cvtColor(
        image, cv2.COLOR_BGR2YCrCb
    )

    y, cr, cb = cv2.split(ycrcb)

    y_float = y.astype(np.float32)

    sign = 1 if direction == "increase" else -1

    if method == "gamma":
        gamma = 1 - 0.65 * strength if direction == "increase" else 1 + strength
        new_y = 255 * (y_float / 255) ** gamma
    elif method == "additive":

        c = sign * 60 * strength

        new_y = y_float + c

    # g(x,y) = k * f(x,y)
    elif method == "multiplication":

        if direction == "increase":
            k = 1 + 0.8 * strength
        else:
            k = 1 - 0.5 * strength

        new_y = y_float * k

    else:
        return image.copy()

    new_y = to_uint8(new_y)

    return cv2.cvtColor(
        cv2.merge((new_y, cr, cb)),
        cv2.COLOR_YCrCb2BGR
    )


# ==================================================
# 8. Contrast Enhancement
# ==================================================

def enhance_contrast(
    image,
    method="equalize",
    strength=0.5
):

    if method == "none" or strength <= 0:
        return image.copy()

    ycrcb = cv2.cvtColor(
        image, cv2.COLOR_BGR2YCrCb
    )

    y, cr, cb = cv2.split(ycrcb)

    # Histogram Equalization
    if method == "equalize":

        new_y = cv2.equalizeHist(y)

    # Contrast Stretching
    elif method == "stretch":

        low, high = np.percentile(y, (2, 98))

        if high - low < 1:
            return image.copy()

        new_y = to_uint8(
            (y.astype(np.float32) - low)
            * 255 / (high - low)
        )

    # CLAHE
    elif method == "clahe":

        clahe = cv2.createCLAHE(
            clipLimit=2 + 3 * strength,
            tileGridSize=(8, 8)
        )

        new_y = clahe.apply(y)

    # Multiplicative contrast
    elif method == "multiplication":

        k = 1 + strength

        new_y = to_uint8(
            k * (y.astype(np.float32) - 128)
            + 128
        )

    else:
        return image.copy()

    if method != "multiplication":

        alpha = min(1.0, strength * 2)

        new_y = cv2.addWeighted(
            y, 1 - alpha,
            new_y, alpha,
            0
        )

    return cv2.cvtColor(
        cv2.merge((new_y, cr, cb)),
        cv2.COLOR_YCrCb2BGR
    )


# ==================================================
# 9. Image Sharpening
# Unsharp Masking and Laplacian
# ==================================================

def sharpen_image(image, method="unsharp", strength=0.5, radius=1.6, detail_threshold=3):
    if method == "none" or strength <= 0:
        return image.copy()
    ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)
    y = ycc[:,:,0].astype(np.float32)
    if method == "laplacian":
        detail = -cv2.Laplacian(y, cv2.CV_32F, ksize=1)
        gain = strength * 0.8
    elif method in ("unsharp", "high_boost"):
        detail = y - cv2.GaussianBlur(y, (0,0), radius)
        gain = strength * (3.0 if method == "high_boost" else 2.2)
    else:
        return image.copy()
    detail = np.sign(detail) * np.maximum(np.abs(detail)-detail_threshold, 0)
    ycc[:,:,0] = to_uint8(y + np.clip(gain * detail, -55, 55))
    return cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)


# ==================================================
# 10. Canny Edge Detection
# ==================================================

def detect_edges(
    image,
    low_threshold=50,
    high_threshold=150
):

    gray = cv2.cvtColor(
        image, cv2.COLOR_BGR2GRAY
    )

    blurred = cv2.GaussianBlur(
        gray, (3, 3), 0
    )

    return cv2.Canny(
        blurred,
        low_threshold,
        high_threshold
    )


# ==================================================
# Histogram calculation
# ==================================================

def calculate_histogram(image):

    if image.ndim == 3:

        gray = cv2.cvtColor(
            image, cv2.COLOR_BGR2GRAY
        )

    else:
        gray = image

    return cv2.calcHist(
        [gray], [0], None, [256], [0, 256]
    ).ravel()


# ==================================================
# Save individual processing stages
# ==================================================

def save_stage(stages, name, before, after):

    stages[name] = {
        "before": before.copy(),
        "after": after.copy()
    }


# ==================================================
# Main enhancement pipeline
# ==================================================

def enhance_image(
    image,
    mode="auto",
    denoise="none",
    contrast="none",
    sharpen="none",
    strength=0.5,
    brightness="additive",
    brightness_direction="increase",
    noise_type="auto",
    canny_low=50,
    canny_high=150,
    denoise_strength=None, brightness_strength=None, contrast_strength=None,
    sharpen_strength=None, sharpen_radius=1.6, detail_threshold=3,
    adaptive_canny=True, extra_enhance=True
):

    if image is None or image.size == 0:
        raise ValueError("Invalid image")

    strength = float(np.clip(strength, 0, 1))

    original = image.copy()
    enhanced = image.copy()

    stages = {}
    applied = []

    estimated_noise = estimate_noise_type(original)

    selected_noise = (
        estimated_noise
        if noise_type == "auto"
        else noise_type
    )

    before_metrics = image_metrics(original)

    # OFF MODE
    if mode == "off" or (mode == "auto" and strength == 0):

        edges = detect_edges(
            original, canny_low, canny_high
        )

        return original, edges, stages, {
            "before": before_metrics,
            "after": before_metrics.copy(),
            "applied": [],
            "noise_type": selected_noise
        }

    ds, bs, cs, ss = [strength if v is None else float(np.clip(v,0,1)) for v in (denoise_strength, brightness_strength, contrast_strength, sharpen_strength)]
    if mode == "auto":
        sigma = before_metrics["Estimated noise"]
        denoise = {"impulse":"median", "gaussian":"nlmeans", "speckle":"lee"}.get(selected_noise,"none")
        if sigma < 2 and selected_noise != "impulse":
            denoise = "none"
        ds = strength * float(np.clip(sigma / 15, .25, 1))
        brightness = contrast = sharpen = "none"

    # ==========================================
    # Stage 1: Denoising
    # ==========================================

    previous = enhanced.copy()

    if mode == "auto" and selected_noise == "impulse":
        enhanced = adaptive_impulse_filter(enhanced, strength)
        denoise = "adaptive median"
        if image_metrics(enhanced)["Estimated noise"] > 4:
            enhanced = nlmeans_filter(enhanced, max(.4, strength))
            denoise += " + nlmeans"
    else:
        enhanced = denoise_image(enhanced, method=denoise, strength=ds)

    save_stage(
        stages,
        f"1. Denoising ({denoise})",
        previous,
        enhanced
    )

    if denoise != "none":
        applied.append(f"Denoising: {denoise}")

    # ==========================================
    # Stage 2: Brightness Enhancement
    # ==========================================

    previous = enhanced.copy()

    if mode == "auto":
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        median = float(np.median(gray))
        if median < 100 or median > 195:
            brightness = "gamma" if extra_enhance else "additive"
            brightness_direction = "increase" if median < 100 else "decrease"
            bs = strength * min(1, abs(median-128)/90)
    enhanced = enhance_brightness(
        enhanced,
        strength=bs,
        method=brightness,
        direction=brightness_direction
    )

    save_stage(
        stages,
        f"2. Brightness ({brightness})",
        previous,
        enhanced
    )

    if brightness != "none":
        applied.append(f"Brightness: {brightness}")

    # ==========================================
    # Stage 3: Contrast Enhancement
    # ==========================================

    previous = enhanced.copy()

    if mode == "auto":
        gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
        lo, hi = np.percentile(gray, [5,95])
        if hi-lo < 110:
            contrast = "clahe" if extra_enhance else "stretch"
            cs = strength * .6
    enhanced = enhance_contrast(
        enhanced,
        method=contrast,
        strength=cs
    )

    save_stage(
        stages,
        f"3. Contrast ({contrast})",
        previous,
        enhanced
    )

    if contrast != "none":
        applied.append(f"Contrast: {contrast}")

    # ==========================================
    # Stage 4: Image Sharpening
    # ==========================================

    previous = enhanced.copy()

    if mode == "auto":
        m = image_metrics(enhanced)
        if m["Sharpness"] < 250 and m["Estimated noise"] < 7 and m["Contrast"] > 8:
            sharpen = "unsharp"
            ss = min(1, strength * 1.3)
            detail_threshold = max(1, 1.2*m["Estimated noise"])
    enhanced = sharpen_image(
        enhanced,
        method=sharpen,
        strength=ss, radius=sharpen_radius, detail_threshold=detail_threshold
    )

    save_stage(
        stages,
        f"4. Sharpening ({sharpen})",
        previous,
        enhanced
    )

    if sharpen != "none":
        applied.append(f"Sharpening: {sharpen}")

    # ==========================================
    # Stage 5: Canny Edge Detection
    # ==========================================

    if mode == "auto" and adaptive_canny:
        g = cv2.GaussianBlur(cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY),(3,3),0)
        mag = cv2.magnitude(cv2.Sobel(g,cv2.CV_32F,1,0),cv2.Sobel(g,cv2.CV_32F,0,1))
        canny_high = int(np.clip(np.percentile(mag,90),30,255))
        canny_low = max(1,int(canny_high*.4))
    original_edges = detect_edges(
        original,
        canny_low,
        canny_high
    )

    edges = detect_edges(
        enhanced,
        canny_low,
        canny_high
    )

    save_stage(
        stages,
        "5. Canny Edge Detection",
        original_edges,
        edges
    )

    applied.append("Canny Edge Detection")

    # ==========================================
    # Final Enhancement
    # ==========================================

    save_stage(
        stages,
        "6. Final Enhancement",
        original,
        enhanced
    )

    dip_report = {
        "before": before_metrics,
        "after": image_metrics(enhanced),
        "applied": applied,
        "noise_type": selected_noise,
        "denoise_method": denoise,
        "brightness_method": brightness,
        "contrast_method": contrast,
        "sharpen_method": sharpen,
        "canny_thresholds": (canny_low,canny_high)
    }

    return enhanced, edges, stages, dip_report