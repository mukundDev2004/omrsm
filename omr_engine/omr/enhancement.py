import cv2
import numpy as np

def enhance_document_image(img):
    """
    Applies smartphone-style document enhancement:
    1. Flatten Background (Remove Shadows/Grain)
    2. Normalize Contrast (Ink vs White)
    3. Sharpen Edges (Crisp Bubbles)
    4. Clean Micro-Noise
    """
    # Work in grayscale
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
        
    # 1. Flatten Background (Shadow Removal)
    flat = flatten_background(gray)
    
    # 2. Normalize Contrast (CLAHE)
    contrasted = normalize_local_contrast(flat)
    
    # 3. Sharpen Edges
    sharpened = sharpen_image(contrasted)
    
    # 4. Clean Micro-Noise
    cleaned = clean_micro_noise(sharpened)
    
    # Return 3-channel for consistency with rest of pipeline
    return cv2.cvtColor(cleaned, cv2.COLOR_GRAY2BGR)

def flatten_background(gray):
    """
    Removes shadows and uneven lighting by dividing by the estimated background.
    """
    # Estimate background: Large kernel dilation + Median blur
    # This removes text/lines, leaving only the background illumination.
    
    # Kernel size depends on image size, but 2000x3000 is standard here.
    # We need a kernel larger than the text/bubbles.
    k_size = 51 # Large enough to bridge text
    dilated = cv2.dilate(gray, np.ones((k_size, k_size), np.uint8))
    
    # Median blur to smooth out the blockiness of dilation
    bg = cv2.medianBlur(dilated, 21)
    
    # Division Normalization: result = 255 * (img / bg)
    # Avoid div by zero
    diff = 255 - cv2.absdiff(gray, bg)
    
    # A better math for "flattening" is division:
    # out = img / bg
    # checking for zeros
    with np.errstate(divide='ignore', invalid='ignore'):
         norm = gray.astype(float) / bg.astype(float)
    
    # Clip and rescale
    norm = np.nan_to_num(norm) # Fix NaNs from division by zero
    norm = norm * 255
    norm[norm > 255] = 255
    norm = norm.astype(np.uint8)
    
    return norm

def normalize_local_contrast(gray):
    """
    Applies CLAHE (Contrast Limited Adaptive Histogram Equalization)
    to make ink pop against the now-white background.
    """
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    return clahe.apply(gray)

def sharpen_image(gray):
    """
    Unsharp masking to crisp up edges.
    """
    gaussian = cv2.GaussianBlur(gray, (0, 0), 2.0)
    # mixture: 1.5 * original - 0.5 * blurred
    sharpened = cv2.addWeighted(gray, 1.5, gaussian, -0.5, 0)
    return sharpened

def clean_micro_noise(gray):
    """
    Morphological opening to remove tiny specks.
    """
    # Very small kernel, just to kill 1px noise
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    # Closing fills gaps, Opening removes noise.
    # We want to remove black noise on white paper?
    # In inverted logic (text is white), open removes small white spots.
    # In normal logic (text is black), 'close' removes small black spots? 
    # Wait, 'Opening': Erosion then Dilation. Removes bright spots on dark background.
    # 'Closing': Dilation then Erosion. Removes dark spots on bright background.
    
    # Since text is dark (low value), we want to remove dark specks.
    # So we use CLOSING? No, dark specks are "holes" in the bright background.
    # Closing removes small holes (dark spots).
    
    cleaned = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel)
    return cleaned
