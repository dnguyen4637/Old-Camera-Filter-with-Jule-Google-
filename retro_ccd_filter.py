import cv2
import numpy as np

"""
Why 'less detail is better' for retro CCD aesthetics:

Modern smartphone sensors and ISPs (Image Signal Processors) aggressively sharpen,
denoise, and tonemap images to maximize local contrast and perceived detail. This creates
a clinical, hyper-real look.

Vintage CCD sensors had lower resolution, optical low-pass filters to prevent moire, and
limited dynamic range. By deliberately reducing micro-contrast (softness/halation),
crushing the shadows (removing detail in the darks), and adding physical grain, we
abstract the image slightly. This forces the viewer to look at the overall light and color
composition rather than being distracted by hyper-detailed textures. It creates a more
organic, painterly, and moody atmospheric visual feel that leaves more to the imagination.
"""

def apply_halation(img_f, threshold=0.9, blur_radius=15, intensity=0.5):
    """
    Isolate the brightest highlights and apply a subtle Gaussian bloom.
    Expects float32 image in range [0, 1].
    """
    # Calculate luminance
    luminance = 0.299 * img_f[:,:,2] + 0.587 * img_f[:,:,1] + 0.114 * img_f[:,:,0]

    # Create mask for highlights
    mask = np.clip((luminance - threshold) / (1.0 - threshold + 1e-5), 0, 1)

    # Extract highlights
    highlights = img_f * mask[:,:,np.newaxis]

    # Blur highlights
    bloom = cv2.GaussianBlur(highlights, (blur_radius*2+1, blur_radius*2+1), 0)

    # Add bloom to original image
    result = img_f + bloom * intensity
    return np.clip(result, 0, 1)

def crush_blacks(img_f, black_point=0.1, white_point=0.95):
    """
    Narrow the dynamic range by crushing the blacks.
    Expects float32 image in range [0, 1].
    """
    # Map [black_point, white_point] to [0, 1]
    result = (img_f - black_point) / (white_point - black_point + 1e-5)
    result = np.clip(result, 0, 1)

    # Apply a subtle curve to further crush blacks
    result = np.power(result, 1.2)
    return result

def color_shift(img_f):
    """
    Shift mid-tones toward a warm cream and deep shadows toward a cool teal/blue.
    Expects float32 image in range [0, 1], BGR format.
    """
    # Split channels
    b, g, r = cv2.split(img_f)

    # Calculate luminance for selective adjustments
    luminance = 0.299 * r + 0.587 * g + 0.114 * b

    # Shadow mask (higher in dark areas)
    shadow_mask = np.clip(1.0 - luminance * 2.5, 0, 1)

    # Midtone mask (bell curve peaking around 0.5)
    midtone_mask = np.clip(1.0 - np.abs(luminance - 0.5) * 2.0, 0, 1)

    # Shift shadows towards cool teal/blue (boost B and G, reduce R in shadows)
    b = b + shadow_mask * 0.15
    g = g + shadow_mask * 0.05
    r = r - shadow_mask * 0.05

    # Shift midtones towards warm cream (boost R and G, reduce B in midtones)
    r = r + midtone_mask * 0.1
    g = g + midtone_mask * 0.08
    b = b - midtone_mask * 0.05

    # Recombine and clip
    result = cv2.merge([b, g, r])
    return np.clip(result, 0, 1)

def add_grain(img_f, intensity=0.08):
    """
    Overlay a fine, non-digital grain texture.
    Expects float32 image in range [0, 1].
    """
    # Generate random Gaussian noise
    noise = np.random.normal(0, 1, img_f.shape).astype(np.float32)

    # Blur the noise slightly to make it clumpy and physical rather than sharp digital pixels
    noise = cv2.GaussianBlur(noise, (3, 3), 0.5)

    # Scale noise
    noise = noise * intensity

    # Add noise
    result = img_f + noise
    return np.clip(result, 0, 1)

def process_frame(img):
    """
    Main processing function to apply all retro CCD effects.
    Input image should be a standard 8-bit BGR image (numpy array from cv2.imread).
    """
    # Convert image to float 0-1
    img_f = img.astype(np.float32) / 255.0

    # 1. Softness & Halation
    img_f = apply_halation(img_f, threshold=0.85, blur_radius=15, intensity=0.4)

    # 2. Subtractive Color & 'Crushed' Blacks
    img_f = crush_blacks(img_f, black_point=0.08, white_point=0.98)

    # 3. Color Shift
    img_f = color_shift(img_f)

    # 4. Film Grain Texture
    img_f = add_grain(img_f, intensity=0.04)

    # Convert back to 8-bit
    result_8u = (img_f * 255.0).astype(np.uint8)
    return result_8u
