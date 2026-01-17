import cv2
import numpy as np

def enhance_image_copy(img, binarize=False):
    """
    Mobile + Scanner robust document enhancement.
    Preserves OMR bubbles and printed text.
    """
    # 1. Grayscale
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img.copy()

    # 2. Illumination correction (background flattening)
    flat = remove_illumination(gray)

    # 3. Local contrast normalization
    contrast = local_contrast(flat)

    # 4. Edge-preserving denoise
    denoised = edge_preserving_denoise(contrast)

    # 5. Smart sharpening
    sharp = smart_sharpen(denoised)

    # 6. Optional binarization (use only for bubble detection)
    if binarize:
        sharp = adaptive_binarize(sharp)

    return cv2.cvtColor(sharp, cv2.COLOR_GRAY2BGR)

def remove_illumination(gray):
    """
    Removes uneven lighting using large-scale Gaussian background estimation.
    """
    # Normalize to float
    gray_f = gray.astype(np.float32) / 255.0

    # Very large blur approximates paper illumination
    bg = cv2.GaussianBlur(gray_f, (0, 0), sigmaX=25, sigmaY=25)

    # Avoid division artifacts
    bg[bg < 0.1] = 0.1

    # Illumination correction
    corrected = gray_f / bg
    corrected = np.clip(corrected, 0, 1)

    return (corrected * 255).astype(np.uint8)

def local_contrast(gray):
    clahe = cv2.createCLAHE(
        clipLimit=2.5,
        tileGridSize=(12, 12)
    )
    return clahe.apply(gray)

def edge_preserving_denoise(gray):
    """
    Removes grain while keeping bubble edges intact.
    """
    return cv2.bilateralFilter(
        gray,
        d=9,
        sigmaColor=50,
        sigmaSpace=50
    )

def smart_sharpen(gray):
    blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.2)
    sharpened = cv2.addWeighted(gray, 1.6, blurred, -0.6, 0)
    return sharpened

def adaptive_binarize(gray):
    return cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=31,
        C=7
    )
