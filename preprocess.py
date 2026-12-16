"""Image preprocessing for SafeStep AI.

Digital-image-processing toolbox used by ``app.py``: noise estimation and
denoising, brightness and contrast enhancement, sharpening, Canny edges and a
fully automatic, image-adaptive enhancement pipeline.

Design notes
------------
* Every luminance-only operation runs on the L channel of CIE Lab, so hue and
  saturation are left alone.  Nothing here shifts colours by operating on B, G
  and R independently.
* All arithmetic is done in float32 and clipped only once, at the end, through
  a soft knee, so highlights and shadows are compressed instead of flattened.
* ``mode="auto"`` measures the image first (exposure, contrast, haze, colour
  cast, noise, sharpness) and then applies only the corrections the image
  actually needs.  Several candidate strengths are generated and the best one
  is chosen by a no-reference quality score.
* ``mode="manual"`` keeps the original controls and their meaning; each
  operation is implemented more carefully than before.
"""

import cv2
import numpy as np


# ==================================================
# Utility functions
# ==================================================

# ITU-R BT.601 luma weights, used for luminance statistics only.
_LUMA = np.array([0.114, 0.587, 0.299], dtype=np.float32)  # BGR order


def to_uint8(image):
    return np.clip(image, 0, 255).astype(np.uint8)


def get_kernel_size(strength):
    if strength < 0.35:
        return 3
    elif strength < 0.75:
        return 5
    return 7


def _to_float(image):
    return image.astype(np.float32) / 255.0


def _from_float(image):
    return np.clip(image * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _as_bgr(image):
    """Accept gray or BGR input and always return 3-channel BGR."""
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def _split_lab(image):
    """Return (L, a, b) with L as float32 in 0..255 and a, b as uint8."""
    lab = cv2.cvtColor(_as_bgr(image), cv2.COLOR_BGR2LAB)
    return lab[..., 0].astype(np.float32), lab[..., 1], lab[..., 2]


def _merge_lab(L, a, b):
    lab = np.empty(L.shape + (3,), dtype=np.uint8)
    lab[..., 0] = np.clip(L + 0.5, 0, 255).astype(np.uint8)
    lab[..., 1] = a
    lab[..., 2] = b
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _luminance(image):
    """Perceptual luminance in 0..255 (float32)."""
    return cv2.cvtColor(_as_bgr(image), cv2.COLOR_BGR2GRAY).astype(np.float32)


def _smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / max(edge1 - edge0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _soft_clip(values, knee=0.88):
    """Compress a float array in 0..1 near white instead of hard clipping.

    Below ``knee`` the value is untouched; above it the remaining headroom is
    filled with a smooth exponential approach to 1.0.  This keeps highlight
    texture (sky, wet pavement glare) alive after brightening.
    """
    out = np.clip(values, 0.0, None)
    head = max(1.0 - knee, 1e-3)
    high = out > knee
    out[high] = knee + head * (1.0 - np.exp(-(out[high] - knee) / head))
    return out


def _soft_toe(values, toe=0.06):
    """Mirror of :func:`_soft_clip` for the black end."""
    out = np.clip(values, None, 1.0)
    foot = max(toe, 1e-3)
    low = out < foot
    out[low] = foot * np.exp((out[low] - foot) / foot)
    return out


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


def _robust_noise_sigma(gray):
    """Estimate the additive noise floor of an image.

    A Laplacian-like mask responds to noise but not to smooth gradients, and
    the per-block mean of its absolute response is then read at the 5th
    percentile: the quietest parts of the frame give the noise level, while
    texture, edges and detail sit above it.  A plain global mean would report
    gravel or brick as "noise".
    """
    g = np.asarray(gray, dtype=np.float32)
    if g.ndim == 3:
        g = _luminance(g)
    h, w = g.shape
    if h < 9 or w < 9:
        return 0.0

    kernel = np.array(
        [[1, -2, 1], [-2, 4, -2], [1, -2, 1]], dtype=np.float32
    )
    response = np.abs(
        cv2.filter2D(g, cv2.CV_32F, kernel, borderType=cv2.BORDER_REFLECT)
    ) * (np.sqrt(np.pi / 2.0) / 6.0)

    blocks = cv2.blur(response, (8, 8))
    return float(np.percentile(blocks, 5))


def image_metrics(image):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    return {
        "Brightness": float(np.mean(gray)),
        "Contrast": float(np.std(gray)),
        "Sharpness": float(
            cv2.Laplacian(gray, cv2.CV_64F).var()
        ),
        "Estimated noise": _robust_noise_sigma(gray),
        "Entropy": calculate_entropy(gray)
    }


# ==================================================
# Automatic noise estimation
# ==================================================

def impulse_mask(image):
    """Mask of isolated salt/pepper pixels.

    A pixel is an impulse when it sits at the black or white limit and is far
    from its local median, or when it deviates very strongly on a locally flat
    patch (a JPEG-softened dot).  Thresholds scale with the measured noise so
    textured scenes (brick, gravel, foliage) are not flagged wholesale.
    """
    image = _as_bgr(image)
    sigma = _robust_noise_sigma(_luminance(image))

    median = cv2.medianBlur(image, 3)
    delta = image.astype(np.int16) - median.astype(np.int16)
    magnitude = np.max(np.abs(delta), axis=2)

    # A true impulse is also a local extremum: it stands above (or below)
    # every neighbour.  JPEG ringing next to an edge is not.
    kernel = np.ones((3, 3), np.uint8)
    local_max = cv2.dilate(image, kernel)
    local_min = cv2.erode(image, kernel)
    isolated_bright = (image >= 250) & (image >= local_max)
    isolated_dark = (image <= 5) & (image <= local_min)
    extreme = np.any(isolated_bright | isolated_dark, axis=2)
    at_limit = extreme & (magnitude >= max(60.0, 8.0 * sigma))

    median_gray = cv2.cvtColor(median, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(median_gray, (5, 5), 0)
    flat = np.abs(median_gray.astype(np.int16) - smooth.astype(np.int16)) < 6
    on_flat = flat & (magnitude >= max(70.0, 8.0 * sigma))

    return at_limit | on_flat


def adaptive_impulse_filter(image, strength):
    """Median-based impulse removal that only touches flagged pixels."""
    result = image.copy()
    passes = 3 if strength >= 0.75 else (2 if strength >= 0.35 else 1)
    kernel = 3 if strength < 0.35 else 5
    for _ in range(passes):
        mask = impulse_mask(result)
        if not mask.any():
            break
        median = cv2.medianBlur(result, kernel)
        result[mask] = median[mask]
    return result


def impulse_statistics(image):
    """Return (ratio, isolated_ratio) for impulse-like pixels.

    ``isolated_ratio`` is the share of flagged pixels that have at most one
    other flagged neighbour.  Real salt/pepper noise is sparse and isolated;
    JPEG ringing and fine texture come in clusters.
    """
    mask = impulse_mask(image)
    ratio = float(np.mean(mask))
    if ratio <= 0:
        return ratio, 0.0
    density = cv2.blur(mask.astype(np.float32), (3, 3))
    isolated = density <= (1.6 / 9.0)
    return ratio, float(isolated[mask].mean())


def estimate_noise_type(image):

    image = _as_bgr(image)
    gray = _luminance(image)

    ratio, isolated = impulse_statistics(image)

    # Impulse noise: sparse, extreme, isolated pixels.
    if ratio > 0.004 and isolated > 0.78:
        return "impulse"

    sigma = _robust_noise_sigma(gray)

    if sigma < 1.5:
        return "none"

    # Speckle is multiplicative: the local standard deviation grows with the
    # local mean.  Gaussian noise is additive: it does not.
    local_mean = cv2.blur(gray, (7, 7))
    local_var = np.maximum(
        cv2.blur(gray ** 2, (7, 7)) - local_mean ** 2, 0
    )
    local_std = np.sqrt(local_var)

    gradient = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    flat = (
        (gradient < np.percentile(gradient, 50))
        & (local_mean > 20)
        & (local_mean < 235)
    )

    means = local_mean[flat]
    deviations = local_std[flat]

    if means.size > 200:
        spread = np.std(means)
        if spread > 8 and np.std(deviations) > 0.1:
            correlation = np.corrcoef(means, deviations)[0, 1]
            if np.isfinite(correlation) and correlation > 0.7:
                return "speckle"

    return "gaussian"


# ==================================================
# Local statistics shared by the speckle filters
# ==================================================

def local_statistics(image, kernel_size):

    image = image.astype(np.float32)

    mean = cv2.blur(image, (kernel_size, kernel_size))
    mean_square = cv2.blur(image ** 2, (kernel_size, kernel_size))
    variance = np.maximum(mean_square - mean ** 2, 0)

    return mean, variance


def _noise_coefficient(image, kernel_size=7):
    """Estimate the noise coefficient of variation Cu from flat regions.

    Cu = sigma / mean.  Lee, Kuan and Frost all need it; estimating it from the
    image is far more accurate than deriving it from the strength slider.
    """
    image = _as_bgr(image)
    f = image.astype(np.float32)
    mean, variance = local_statistics(f, kernel_size)
    local_cv = np.sqrt(variance) / (mean + 1e-3)

    gray = _luminance(image)
    gradient = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    flat = gradient < np.percentile(gradient, 40)

    values = local_cv[flat]
    values = values[np.isfinite(values)]
    if values.size < 100:
        return 0.10
    return float(np.clip(np.median(values), 0.01, 0.6))


# ==================================================
# 1. Median Filter - Impulse Noise
# ==================================================

def median_filter(image, strength=0.5):
    """Median filter with a 3x3 / 5x5 window.

    A 7x7 median destroys thin structures such as kerbs, lane markings and
    railings, so large strengths iterate a 5x5 pass instead of widening the
    window further.
    """

    k = 3 if strength < 0.35 else 5
    passes = 2 if strength >= 0.75 else 1

    result = image
    for _ in range(passes):
        result = cv2.medianBlur(result, k)
    return result


# ==================================================
# 2. Weighted Mean Filter - Gaussian Noise
# ==================================================

def _binomial_kernel(size):
    row = np.array([1.0])
    for _ in range(size - 1):
        row = np.convolve(row, [1.0, 1.0])
    kernel = np.outer(row, row)
    return (kernel / kernel.sum()).astype(np.float32)


def weighted_mean_filter(image, strength=0.5):
    """Binomial (weighted mean) smoothing, 3x3 or 5x5, in float precision."""

    size = 3 if strength < 0.35 else 5
    kernel = _binomial_kernel(size)

    filtered = cv2.filter2D(
        image.astype(np.float32), -1, kernel,
        borderType=cv2.BORDER_REFLECT
    )
    return to_uint8(filtered)


# ==================================================
# 3. Gaussian Filter - Gaussian Noise
# ==================================================

def gaussian_filter(image, strength=0.5):
    """Gaussian blur whose kernel size follows its sigma.

    The previous version paired sigma with a fixed kernel from the strength
    ladder, which truncates the kernel and visibly blocks up the result.
    """

    sigma = 0.5 + 1.5 * float(np.clip(strength, 0, 1))
    k = int(2 * np.ceil(2.5 * sigma) + 1)
    k = min(k, 15)

    return cv2.GaussianBlur(
        image, (k, k), sigma, borderType=cv2.BORDER_REFLECT
    )


# ==================================================
# 4. Lee Filter - Speckle Noise
# ==================================================

def _speckle_weights(image, strength, kernel_size):
    """Shared local statistics for Lee / Kuan.

    Returns (mean, weight) where weight is the amount of the local detail that
    is kept: 0 means "fully smoothed", 1 means "keep the pixel".
    """
    f = image.astype(np.float32)
    mean, variance = local_statistics(f, kernel_size)

    cu = _noise_coefficient(image) * (0.7 + 0.9 * float(np.clip(strength, 0, 1)))
    cu2 = cu ** 2

    ci2 = variance / (mean ** 2 + 1e-3)
    return f, mean, ci2, cu2


def lee_filter(image, strength=0.5):
    """Lee speckle filter with an image-estimated noise coefficient."""

    strength = float(np.clip(strength, 0, 1))
    k = 5 if strength < 0.75 else 7

    f, mean, ci2, cu2 = _speckle_weights(image, strength, k)

    weight = np.clip(1.0 - cu2 / (ci2 + 1e-6), 0.0, 1.0)
    filtered = mean + weight * (f - mean)

    return to_uint8(filtered)


# ==================================================
# 5. Kuan Filter - Speckle Noise
# ==================================================

def kuan_filter(image, strength=0.5):
    """Kuan speckle filter (MMSE form of Lee, without the zero-weight branch)."""

    strength = float(np.clip(strength, 0, 1))
    k = 5 if strength < 0.75 else 7

    f, mean, ci2, cu2 = _speckle_weights(image, strength, k)

    weight = (1.0 - cu2 / (ci2 + 1e-6)) / (1.0 + cu2)
    weight = np.clip(weight, 0.0, 1.0)

    filtered = mean + weight * (f - mean)

    return to_uint8(filtered)


# ==================================================
# 6. Frost Filter - Speckle Noise
# ==================================================

def frost_filter(image, strength=0.5):
    """Frost filter: exponential, edge-sensitive weighting of the local window.

    Implemented as a set of shifted, per-pixel weighted sums in float32.  The
    damping term uses the coefficient of variation (not its square) and the
    window grows with strength, which is the form Frost's original paper
    describes.
    """

    strength = float(np.clip(strength, 0, 1))
    k = 3 if strength < 0.35 else (5 if strength < 0.75 else 7)
    radius = k // 2

    f = image.astype(np.float32)
    mean, variance = local_statistics(f, k)

    coefficient = np.sqrt(variance) / (mean + 1e-3)      # Ci
    damping = 2.0 / max(strength, 0.05)

    padded = cv2.copyMakeBorder(
        f, radius, radius, radius, radius, cv2.BORDER_REFLECT
    )

    h, w = f.shape[:2]

    weighted_sum = np.zeros_like(f)
    weight_sum = np.zeros_like(f)

    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            distance = float(np.hypot(dx, dy))
            weight = np.exp(-damping * coefficient * distance)
            neighbor = padded[
                radius + dy:radius + dy + h,
                radius + dx:radius + dx + w
            ]
            weighted_sum += weight * neighbor
            weight_sum += weight

    return to_uint8(weighted_sum / (weight_sum + 1e-6))


# ==================================================
# 7. Bilateral Filter - edge-preserving smoothing
# ==================================================

def bilateral_filter(image, strength=0.5):
    """Edge-preserving bilateral filter on L, with gentler chroma smoothing.

    Filtering a and b as hard as L is what causes the colour smearing and
    plastic look of the old version.
    """

    strength = float(np.clip(strength, 0, 1))

    lab = cv2.cvtColor(_as_bgr(image), cv2.COLOR_BGR2LAB)
    L = lab[..., 0]
    a = lab[..., 1]
    b = lab[..., 2]

    sigma = _robust_noise_sigma(L)

    d = 5 + int(round(6 * strength))
    sigma_color = 10 + 55 * strength + 2.0 * sigma
    sigma_space = 3 + 5 * strength

    L_f = cv2.bilateralFilter(
        L, d, sigma_color, sigma_space, borderType=cv2.BORDER_REFLECT
    )
    ab_d = max(3, d - 2)
    a_f = cv2.bilateralFilter(
        a, ab_d, sigma_color * 1.6, sigma_space, borderType=cv2.BORDER_REFLECT
    )
    b_f = cv2.bilateralFilter(
        b, ab_d, sigma_color * 1.6, sigma_space, borderType=cv2.BORDER_REFLECT
    )

    lab[..., 0] = L_f
    lab[..., 1] = a_f
    lab[..., 2] = b_f

    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


# ==================================================
# 8. Non-local means - Gaussian / mixed noise
# ==================================================

def nlmeans_filter(image, strength=0.5):
    """Non-local means with the filter strength tied to the measured noise.

    A fixed h=3+12*strength smooths clean images into wax and under-cleans
    noisy ones; h now follows the estimated sigma of this image.
    """

    image = _as_bgr(image)
    strength = float(np.clip(strength, 0, 1))

    sigma = _robust_noise_sigma(_luminance(image))
    sigma = max(sigma, 1.0)

    h = float(np.clip((0.9 + 1.6 * strength) * sigma, 2.0, 22.0))

    return cv2.fastNlMeansDenoisingColored(
        image, None, h, h * 0.8, 7, 21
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
# Luminance shaping helpers
# ==================================================

def _compress_high(L, knee=225.0):
    """Roll off the top of an L channel so brightening cannot flatten highlights."""
    out = np.clip(L, 0.0, None)
    high = out > knee
    head = max(255.0 - knee, 1e-3)
    out[high] = knee + head * (1.0 - np.exp(-(out[high] - knee) / head))
    return out


def _compress_low(L, toe=16.0):
    """Roll off the bottom of an L channel so darkening cannot crush shadows."""
    out = np.clip(L, None, 255.0)
    low = out < toe
    out[low] = toe * np.exp((out[low] - toe) / max(toe, 1e-3))
    return out


# ==================================================
# 9. Brightness Enhancement
# Additive and Multiplication
# ==================================================

def enhance_brightness(
    image,
    strength=0.5,
    method="additive",
    direction="increase"
):
    """Brightness change on the L channel only, with a soft highlight rolloff.

    The control means exactly what it did before (additive offset, gain, gamma,
    and a direction); the difference is that the result is compressed instead
    of clipped, so brightening no longer produces flat white patches and
    darkening no longer crushes shadows into a single black level.
    """

    if method == "none" or strength <= 0:
        return image.copy()

    strength = float(np.clip(strength, 0, 1))
    increase = direction == "increase"

    L, a, b = _split_lab(image)

    if method == "gamma":

        gamma = 1 - 0.65 * strength if increase else 1 + strength
        new_L = 255.0 * np.power(np.clip(L, 0, 255) / 255.0, gamma)

    elif method == "additive":

        offset = (60.0 * strength) if increase else (-60.0 * strength)
        new_L = L + offset

    elif method == "multiplication":

        gain = (1 + 0.8 * strength) if increase else (1 - 0.5 * strength)
        new_L = L * gain

    else:
        return image.copy()

    new_L = _compress_high(new_L) if increase else _compress_low(new_L)

    return _merge_lab(new_L, a, b)


# ==================================================
# 10. Contrast Enhancement
# ==================================================

def _clipped_equalize(L, clip_fraction=0.01):
    """Histogram equalisation with the histogram clipped at a fraction of the
    pixel count, which stops one huge flat region (sky, road) from eating the
    whole dynamic range."""

    source = np.clip(L, 0, 255).astype(np.uint8)

    hist = cv2.calcHist([source], [0], None, [256], [0, 256]).ravel()
    limit = max(clip_fraction * float(source.size), 1.0)
    hist = np.minimum(hist, limit)

    cdf = np.cumsum(hist)
    if cdf[-1] <= 0:
        return L.copy()

    lut = np.clip(cdf / cdf[-1] * 255.0, 0, 255).astype(np.uint8)
    return lut[source].astype(np.float32)


def enhance_contrast(
    image,
    method="equalize",
    strength=0.5
):
    """Contrast enhancement on L only; hue and saturation are untouched."""

    if method == "none" or strength <= 0:
        return image.copy()

    strength = float(np.clip(strength, 0, 1))

    L, a, b = _split_lab(image)

    if method == "equalize":

        new_L = _clipped_equalize(L)

    elif method == "stretch":

        low, high = np.percentile(L, (1, 99))
        if high - low < 1:
            return image.copy()
        new_L = (L - low) * 255.0 / (high - low)
        new_L = _compress_high(_compress_low(new_L))

    elif method == "clahe":

        clip_limit = 1.6 + 3.4 * strength
        tiles = 8 if max(L.shape) <= 1600 else 12
        clahe = cv2.createCLAHE(
            clipLimit=clip_limit, tileGridSize=(tiles, tiles)
        )
        new_L = clahe.apply(
            np.clip(L, 0, 255).astype(np.uint8)
        ).astype(np.float32)

    elif method == "multiplication":

        # Pivot on this image's own mid-tone rather than a fixed 128, so a
        # dark scene gets more contrast instead of being brightened.
        pivot = float(np.median(L))
        gain = 1 + strength
        new_L = pivot + gain * (L - pivot)
        new_L = _compress_high(_compress_low(new_L))

    else:
        return image.copy()

    if method != "multiplication":

        alpha = min(1.0, strength * 2)
        new_L = (1 - alpha) * L + alpha * new_L

    return _merge_lab(new_L, a, b)


# ==================================================
# 11. Image Sharpening
# Unsharp Masking and Laplacian
# ==================================================

def sharpen_image(image, method="unsharp", strength=0.5, radius=1.6,
                  detail_threshold=3):
    """Noise-aware sharpening on L.

    Detail below the measured noise floor is left alone (that is what stops
    grain from being amplified), the remaining detail is soft-shrunk rather
    than hard-thresholded (no speckle pumping), and the result is mean-matched
    so sharpening does not change overall brightness.
    """

    if method == "none" or strength <= 0:
        return image.copy()

    strength = float(np.clip(strength, 0, 1))

    L, a, b = _split_lab(image)
    sigma = _robust_noise_sigma(L)

    # Noise floor: the user's detail threshold is a minimum, never a ceiling.
    floor = max(float(detail_threshold), 0.9 * sigma)

    if method == "laplacian":

        smoothed = cv2.GaussianBlur(L, (0, 0), 0.7)
        detail = -cv2.Laplacian(smoothed, cv2.CV_32F, ksize=3)
        gain = strength * 1.3

    elif method in ("unsharp", "high_boost"):

        radius = max(float(radius), 0.3)
        blurred = cv2.GaussianBlur(L, (0, 0), radius)
        detail = L - blurred
        gain = strength * (2.1 if method == "unsharp" else 3.3)

    else:
        return image.copy()

    magnitude = np.abs(detail)

    # Soft shrinkage: full detail above the floor, quadratic rolloff below it.
    shrunk = np.maximum(magnitude - floor, 0.0) ** 2 / (magnitude + 1e-3)
    detail = np.sign(detail) * shrunk

    # Overshoot limiter, scaled by the noise floor, to keep halos small.
    limit = 4.0 * floor + 13.0
    detail = np.clip(detail, -limit, limit)

    new_L = L + gain * detail
    new_L = np.clip(new_L, 0, 255)

    # Preserve the mean so sharpening is not a hidden brightness control.
    new_L += float(L.mean() - new_L.mean())
    new_L = np.clip(new_L, 0, 255)

    return _merge_lab(new_L, a, b)


# ==================================================
# 12. Canny Edge Detection
# ==================================================

def detect_edges(
    image,
    low_threshold=50,
    high_threshold=150
):

    if image.ndim == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    low = int(np.clip(low_threshold, 1, 254))
    high = int(np.clip(high_threshold, low + 1, 255))

    return cv2.Canny(gray, low, high, L2gradient=True)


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
# Image analysis (what is actually wrong with this image?)
# ==================================================

def _dark_channel(image, k=15):
    """Per-pixel minimum over colour channels, eroded over a k x k window."""
    f = _to_float(image)
    smallest = np.min(f, axis=2)
    kernel = np.ones((k, k), np.uint8)
    return cv2.erode(smallest, kernel)


def _atmosphere(image, dark_channel):
    """Airlight estimate: mean colour of the brightest dark-channel pixels."""
    f = _to_float(image)
    flat = dark_channel.ravel()
    count = max(1, int(0.001 * flat.size))
    idx = np.argpartition(flat, -count)[-count:]
    values = f.reshape(-1, 3)[idx]
    return np.clip(values.mean(axis=0), 0.3, 0.98)


def _local_std(gray, k=7):
    mean = cv2.blur(gray, (k, k))
    variance = np.maximum(cv2.blur(gray ** 2, (k, k)) - mean ** 2, 0)
    return np.sqrt(variance)


def _neutral_cast(image, percentile=35):
    """Colour cast measured on near-neutral pixels only.

    Averaging the whole frame is fooled by a scene that is dominated by one
    colour (red brick, autumn leaves, a painted wall).  The grey pixels - road,
    concrete, kerbs, sky - are what actually reveal the illuminant.
    """
    lab = cv2.cvtColor(_as_bgr(image), cv2.COLOR_BGR2LAB).astype(np.float32)
    a = lab[..., 1] - 128.0
    b = lab[..., 2] - 128.0

    chroma = np.hypot(a, b)
    mask = chroma <= np.percentile(chroma, percentile)
    if int(mask.sum()) < 50:
        mask = np.ones(chroma.shape, dtype=bool)

    a_med = float(np.median(a[mask]))
    b_med = float(np.median(b[mask]))
    return a_med, b_med, float(np.hypot(a_med, b_med))


def analyse_image(image):
    """Measure exposure, contrast, haze, colour cast, noise and sharpness.

    Every number is measured on this image, so the automatic pipeline can
    react to the defect the image actually has instead of following a fixed
    script.
    """

    image = _as_bgr(image)

    L = _luminance(image)
    a_med, b_med, cast_strength = _neutral_cast(image)

    p01, p05, p50, p95, p99 = np.percentile(L, [1, 5, 50, 95, 99])

    dark = _dark_channel(image)

    # Haze veil: a bright dark-channel plus flattened local contrast in the
    # brighter half of the scene.  Both are needed; a dark forest scene has a
    # low dark channel even through fog.
    bright = L > np.percentile(L, 70)
    bright_std = float(_local_std(L)[bright].mean())
    veil = float(np.clip((float(dark.mean()) - 0.28) / 0.25, 0.0, 1.0))
    flatness = float(np.clip((22.0 - bright_std) / 22.0, 0.0, 1.0))
    haze = veil * flatness

    sigma = _robust_noise_sigma(L)

    gradient_x = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(gradient_x, gradient_y)
    acutance = float(magnitude.mean() / (float(np.std(L)) + 1e-3))

    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1]

    return {
        "mean": float(L.mean()),
        "median": float(p50),
        "p01": float(p01),
        "p05": float(p05),
        "p95": float(p95),
        "p99": float(p99),
        "dynamic_range": float(p95 - p05),
        "std": float(np.std(L)),
        "shadow_clip": float(np.mean(L < 4)),
        "highlight_clip": float(np.mean(L > 251)),
        "cast_strength": cast_strength,
        "cast_a": a_med,
        "cast_b": b_med,
        "haze": float(haze),
        "bright_std": bright_std,
        "dark_channel": float(dark.mean()),
        "noise_sigma": float(sigma),
        "impulse_ratio": float(impulse_statistics(image)[0]),
        "impulse_isolated": float(impulse_statistics(image)[1]),
        "acutance": acutance,
        "saturation": float(saturation.mean()),
        "sat_clip": float(np.mean(saturation > 245))
    }


def _white_balance(image, weight):
    """Grey-world white balance with luminance held constant."""

    weight = float(np.clip(weight, 0, 1))
    if weight <= 0:
        return image.copy()

    f = _to_float(image)

    lab = cv2.cvtColor(_as_bgr(image), cv2.COLOR_BGR2LAB).astype(np.float32)
    chroma = np.hypot(lab[..., 1] - 128.0, lab[..., 2] - 128.0)
    mask = chroma <= np.percentile(chroma, 35)

    if int(mask.sum()) < 50:
        means = f.reshape(-1, 3).mean(axis=0)
    else:
        means = f[mask].mean(axis=0)

    if np.min(means) < 1e-3:
        return image.copy()

    gains = means.mean() / means
    gains = 1.0 + weight * (gains - 1.0)

    lum_before = float((f * _LUMA).sum(axis=2).mean())
    corrected = f * gains
    lum_after = float((corrected * _LUMA).sum(axis=2).mean())

    if lum_after > 1e-6:
        corrected *= lum_before / lum_after

    corrected = _soft_toe(_soft_clip(corrected))

    return _from_float(corrected)


def _auto_exposure(image, weight, target=118.0):
    """Gamma correction toward a target mid-tone, with the top end protected."""

    weight = float(np.clip(weight, 0, 1))
    if weight <= 0:
        return image.copy()

    L, a, b = _split_lab(image)

    median = float(np.median(L))
    if median <= 2.0:
        return image.copy()

    gamma = np.log(target / 255.0) / np.log(max(median, 2.0) / 255.0)
    gamma = float(np.clip(gamma, 0.35, 2.5))

    curve = 255.0 * np.power(np.clip(L, 0, 255) / 255.0, gamma)

    # Do not let the lift blow out sky or wet highlights.
    protection = 1.0 - 0.65 * _smoothstep(190.0, 250.0, L)

    new_L = L + weight * protection * (curve - L)

    return _merge_lab(np.clip(new_L, 0, 255), a, b)


def dehaze(image, strength=0.6, patch=15):
    """Dark-channel-prior dehazing (He et al.) with a smooth transmission map."""

    strength = float(np.clip(strength, 0, 1))
    if strength <= 0:
        return image.copy()

    f = _to_float(image)

    dark = _dark_channel(image, patch)
    airlight = _atmosphere(image, dark)

    normalised = f / (airlight + 1e-6)
    transmission = 1.0 - 0.92 * np.min(normalised, axis=2)

    kernel = np.ones((patch, patch), np.uint8)
    transmission = cv2.erode(transmission, kernel)
    transmission = cv2.GaussianBlur(
        transmission.astype(np.float32), (0, 0), max(patch, 11) / 3.0
    )
    transmission = np.clip(transmission, 0.22, 1.0)

    recovered = (f - airlight) / transmission[..., None] + airlight
    recovered = np.clip(recovered, 0.0, 1.0)

    blended = (1.0 - strength) * f + strength * recovered

    return _from_float(np.clip(blended, 0, 1))


# ==================================================
# No-reference quality score
# ==================================================

def _score_stats(image, max_side=900):
    """Cheap statistics used by the candidate ranking.

    The statistics that are only compared between candidates are measured on
    a downscaled copy (identical treatment for every candidate, so the ranking
    is unaffected); clipping and noise are measured at full resolution.
    """

    full = _as_bgr(image)
    L_full = _luminance(full)

    h, w = L_full.shape
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        small = cv2.resize(
            full, (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA
        )
    else:
        small = full

    image = small
    L = _luminance(small)

    std = float(np.std(L))
    mean = float(L.mean())

    gradient_x = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gradient_y = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    acutance = float(np.hypot(gradient_x, gradient_y).mean() / (std + 1e-3))

    _, _, cast_strength = _neutral_cast(image)

    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1]

    return {
        "std": std,
        "mean": mean,
        "entropy": calculate_entropy(L.astype(np.uint8)),
        "acutance": acutance,
        "clip_high": float(np.mean(L_full > 251)),
        "clip_low": float(np.mean(L_full < 4)),
        "noise_sigma": _robust_noise_sigma(L_full),
        "cast": cast_strength,
        "sat_clip": float(np.mean(saturation > 245))
    }


def quality_score(image, reference=None):
    """No-reference quality proxy used only to rank auto candidates.

    Rewards contrast, information content and relative acutance; penalises
    clipping, added noise, a strong colour cast, an off-centre exposure and
    blown saturation.  When ``reference`` (the image before processing) is
    given, the clipping and noise penalties only count damage *beyond* what the
    reference already had, so an honest improvement is not punished for the
    noise the original carried.

    It is a ranking device, not an absolute quality claim.
    """

    stats = _score_stats(image)

    if reference is None:
        ref = None
    elif isinstance(reference, dict):
        ref = reference
    else:
        ref = _score_stats(reference)

    contrast_term = min(stats["std"], 62.0) / 62.0
    entropy_term = stats["entropy"] / 8.0

    acutance_term = min(stats["acutance"], 2.5) / 2.5

    if ref is None:
        clip_penalty = stats["clip_high"] * 10.0 + stats["clip_low"] * 10.0
        noise_penalty = min(stats["noise_sigma"], 20.0) / 20.0
        sat_penalty = stats["sat_clip"] * 10.0
    else:
        clip_penalty = (
            max(0.0, stats["clip_high"] - ref["clip_high"] - 0.001) * 10.0
            + max(0.0, stats["clip_low"] - ref["clip_low"] - 0.001) * 10.0
        )
        noise_penalty = max(0.0, stats["noise_sigma"] - ref["noise_sigma"] - 1.0) / 20.0
        sat_penalty = max(0.0, stats["sat_clip"] - ref["sat_clip"] - 0.001) * 10.0

    return float(
        1.10 * contrast_term
        + 0.45 * entropy_term
        + 0.65 * acutance_term
        - 2.60 * clip_penalty
        - 0.90 * noise_penalty
        - 0.35 * min(stats["cast"], 20.0) / 20.0
        - 0.30 * abs(stats["mean"] - 122.0) / 122.0
        - 0.45 * sat_penalty
    )


# ==================================================
# Automatic pipeline
# ==================================================

def _quick_stats(image):
    """Cheap re-measurement used between auto stages."""
    L = _luminance(image)
    p05, p50, p95 = np.percentile(L, [5, 50, 95])
    gx = cv2.Sobel(L, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(L, cv2.CV_32F, 0, 1, ksize=3)
    acutance = float(np.hypot(gx, gy).mean() / (float(np.std(L)) + 1e-3))
    return {
        "median": float(p50),
        "dynamic_range": float(p95 - p05),
        "std": float(np.std(L)),
        "acutance": acutance,
        "noise_sigma": _robust_noise_sigma(L)
    }


def _tone_chain(image, strength, extra_enhance, reference, margin=0.008):
    """Exposure, contrast and sharpening, each kept only if it helps."""

    steps = []
    current = image.copy()
    current_score = quality_score(current, reference)

    def keep(name, candidate):
        nonlocal current, current_score
        score = quality_score(candidate, reference)
        if score > current_score + margin:
            steps.append((name, current, candidate))
            current = candidate
            current_score = score
        return current

    stats = _quick_stats(current)

    exposure_weight = 0.0
    if stats["median"] < 108:
        exposure_weight = float(np.clip((108 - stats["median"]) / 70.0, 0, 1))
    elif stats["median"] > 178:
        exposure_weight = -float(np.clip((stats["median"] - 178) / 65.0, 0, 1))

    if abs(exposure_weight) > 0.06:
        if exposure_weight > 0:
            candidate = _auto_exposure(current, exposure_weight * strength, 118.0)
        else:
            candidate = _auto_exposure(current, -exposure_weight * strength, 168.0)
        keep("Brightness (adaptive gamma)", candidate)

    stats = _quick_stats(current)

    deficit = float(np.clip((172.0 - stats["dynamic_range"]) / 110.0, 0, 1))
    if deficit > 0.10:
        method = "clahe" if extra_enhance else "stretch"
        amount = float(np.clip(0.30 + 0.60 * deficit, 0.3, 0.9)) * strength
        keep(f"Contrast ({method})", enhance_contrast(current, method, amount))

    stats = _quick_stats(current)

    sharp_deficit = float(np.clip((1.60 - stats["acutance"]) / 1.60, 0, 1))
    if sharp_deficit > 0.10 and stats["noise_sigma"] < 8.0:
        amount = min(0.45, float(np.clip(0.25 + 0.75 * sharp_deficit, 0.15, 0.9)) * strength)
        threshold = max(2.0, 1.1 * stats["noise_sigma"])
        keep(
            "Sharpening (unsharp, noise-aware)",
            sharpen_image(current, "unsharp", amount, radius=1.4,
                          detail_threshold=threshold)
        )

    return current, steps


def _auto_enhance(image, strength, noise_type, extra_enhance, stages, applied):
    """Run the full automatic pipeline and report every decision it took.

    Corrective stages are offered to a no-reference quality score and kept
    only when they measurably improve the image, so a clean photo is left
    nearly untouched while a hazy, dark or washed-out one gets fixed.
    """

    info = analyse_image(image)
    current = image.copy()
    reference = _score_stats(image)
    current_score = quality_score(current, reference)

    methods = {
        "denoise": "none",
        "brightness": "none",
        "contrast": "none",
        "sharpen": "none",
        "white_balance": "none",
        "dehaze": "none"
    }
    decisions = []
    margin = 0.008

    def consider(name, candidate):
        """Keep a stage only if the quality score improves."""
        nonlocal current, current_score
        score = quality_score(candidate, reference)
        accepted = score > current_score + margin
        decisions.append({
            "stage": name,
            "score_before": round(current_score, 4),
            "score_after": round(score, 4),
            "accepted": bool(accepted)
        })
        if accepted:
            before = current
            current = candidate
            current_score = score
            return before
        return None

    # ---------- 1. Impulse noise ----------
    if info["impulse_ratio"] > 0.004 and info["impulse_isolated"] > 0.78:
        candidate = adaptive_impulse_filter(current, max(0.35, strength))
        before = consider("Denoising (adaptive median, impulse)", candidate)
        if before is not None:
            save_stage(stages, "Denoising (adaptive median, impulse)",
                       before, current)
            applied.append("Denoising: adaptive median (impulse)")
            methods["denoise"] = "adaptive median"

    # ---------- 2. Grain / sensor noise ----------
    sigma = _robust_noise_sigma(_luminance(current))
    if sigma >= 2.5:
        pixels = current.shape[0] * current.shape[1]
        if sigma >= 3.5 and pixels <= 2_500_000:
            method = "nlmeans"
        else:
            method = "bilateral"
        amount = float(np.clip(sigma / 12.0, 0.25, 0.85)) * (0.7 + 0.3 * strength)
        candidate = denoise_image(current, method, amount)
        before = consider(f"Denoising ({method})", candidate)
        if before is not None:
            save_stage(stages, f"Denoising ({method})", before, current)
            applied.append(f"Denoising: {method}")
            methods["denoise"] = method

    # ---------- 3. Colour cast ----------
    if extra_enhance and info["cast_strength"] >= 8.0:
        weight = float(np.clip((info["cast_strength"] - 8.0) / 10.0, 0, 1))
        weight *= 0.6 * strength
        candidate = _white_balance(current, weight)
        before = consider("White balance (grey-world)", candidate)
        if before is None and info["cast_strength"] >= 18.0:
            # A cast this strong is not a matter of taste; correct it even if
            # the proxy score does not reward it.
            before = current
            save_stage(stages, "White balance (grey-world)", before, candidate)
            applied.append(
                f"White balance: grey-world (cast {info['cast_strength']:.1f})"
            )
            methods["white_balance"] = "grey-world"
            current = candidate
            current_score = quality_score(current, reference)
            decisions[-1]["accepted"] = True
            decisions[-1]["note"] = "forced: cast above 18"
        if before is not None:
            save_stage(stages, "White balance (grey-world)", before, current)
            applied.append(
                f"White balance: grey-world (cast {info['cast_strength']:.1f})"
            )
            methods["white_balance"] = "grey-world"

    # ---------- 4. Haze ----------
    if extra_enhance and info["haze"] >= 0.12:
        weight = float(np.clip(info["haze"] * 1.4, 0.1, 1.0)) * strength
        candidate = dehaze(current, weight)
        before = consider("Dehazing (dark channel prior)", candidate)
        if before is not None:
            save_stage(stages, "Dehazing (dark channel prior)", before, current)
            applied.append(f"Dehazing: dark channel (haze {info['haze']:.2f})")
            methods["dehaze"] = "dark channel prior"

    # ---------- 5. Tone: pick the best of several strengths ----------
    candidates = [("none", current, [])]
    for multiplier in (0.65, 1.0, 1.35):
        candidate, steps = _tone_chain(
            current, float(np.clip(strength * multiplier, 0, 1)),
            extra_enhance, reference
        )
        candidates.append((f"{multiplier:.2f}", candidate, steps))

    scores = {"none": current_score}
    best_name, best_image, best_steps = candidates[0]
    best_score = current_score

    for name, candidate, steps in candidates[1:]:
        score = quality_score(candidate, reference)
        scores[name] = round(score, 4)
        if score > best_score + margin:
            best_name, best_image, best_steps = name, candidate, steps
            best_score = score

    for stage_name, before, after in best_steps:
        save_stage(stages, stage_name, before, after)
        applied.append(stage_name)
        if stage_name.startswith("Brightness"):
            methods["brightness"] = "adaptive gamma"
        elif stage_name.startswith("Contrast"):
            methods["contrast"] = stage_name.split("(")[-1].rstrip(")")
        elif stage_name.startswith("Sharpening"):
            methods["sharpen"] = "unsharp"

    decisions.append({
        "stage": "Tone chain",
        "selected": best_name,
        "scores": scores
    })

    plan = {
        "diagnosis": info,
        "decisions": decisions,
        "tone_scale": best_name,
        "candidate_scores": scores
    }

    return best_image, methods, plan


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

    image = _as_bgr(image)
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
            "noise_type": selected_noise,
            "denoise_method": "none",
            "brightness_method": "none",
            "contrast_method": "none",
            "sharpen_method": "none",
            "canny_thresholds": (canny_low, canny_high),
            "auto_plan": {}
        }

    ds, bs, cs, ss = [
        strength if v is None else float(np.clip(v, 0, 1))
        for v in (denoise_strength, brightness_strength,
                  contrast_strength, sharpen_strength)
    ]

    plan = {}

    if mode == "auto":

        enhanced, methods, plan = _auto_enhance(
            original, strength, selected_noise, extra_enhance,
            stages, applied
        )

        denoise = methods["denoise"]
        brightness = methods["brightness"]
        contrast = methods["contrast"]
        sharpen = methods["sharpen"]

    else:

        # ==========================================
        # Stage 1: Denoising
        # ==========================================

        previous = enhanced.copy()

        if selected_noise == "impulse" and denoise == "median":
            enhanced = adaptive_impulse_filter(enhanced, ds)
        else:
            enhanced = denoise_image(enhanced, method=denoise, strength=ds)

        save_stage(
            stages,
            f"Denoising ({denoise})",
            previous,
            enhanced
        )

        if denoise != "none":
            applied.append(f"Denoising: {denoise}")

        # ==========================================
        # Stage 2: Brightness Enhancement
        # ==========================================

        previous = enhanced.copy()

        enhanced = enhance_brightness(
            enhanced,
            strength=bs,
            method=brightness,
            direction=brightness_direction
        )

        save_stage(
            stages,
            f"Brightness ({brightness})",
            previous,
            enhanced
        )

        if brightness != "none":
            applied.append(f"Brightness: {brightness}")

        # ==========================================
        # Stage 3: Contrast Enhancement
        # ==========================================

        previous = enhanced.copy()

        enhanced = enhance_contrast(
            enhanced,
            method=contrast,
            strength=cs
        )

        save_stage(
            stages,
            f"Contrast ({contrast})",
            previous,
            enhanced
        )

        if contrast != "none":
            applied.append(f"Contrast: {contrast}")

        # ==========================================
        # Stage 4: Image Sharpening
        # ==========================================

        previous = enhanced.copy()

        enhanced = sharpen_image(
            enhanced,
            method=sharpen,
            strength=ss,
            radius=sharpen_radius,
            detail_threshold=detail_threshold
        )

        save_stage(
            stages,
            f"Sharpening ({sharpen})",
            previous,
            enhanced
        )

        if sharpen != "none":
            applied.append(f"Sharpening: {sharpen}")

    # ==========================================
    # Stage 5: Canny Edge Detection
    # ==========================================

    if mode == "auto" and adaptive_canny:

        g = cv2.GaussianBlur(
            cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY), (3, 3), 0
        )
        mag = cv2.magnitude(
            cv2.Sobel(g, cv2.CV_32F, 1, 0),
            cv2.Sobel(g, cv2.CV_32F, 0, 1)
        )
        canny_high = int(np.clip(np.percentile(mag, 90), 30, 255))
        canny_low = max(1, int(canny_high * 0.4))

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
        "Canny edge detection",
        original_edges,
        edges
    )

    applied.append("Canny Edge Detection")

    # ==========================================
    # Final Enhancement
    # ==========================================

    save_stage(
        stages,
        "Final enhancement",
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
        "canny_thresholds": (canny_low, canny_high),
        "auto_plan": plan
    }

    return enhanced, edges, stages, dip_report
