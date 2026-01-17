import cv2
import numpy as np
from .anchors import detect_anchors

def normalize_perspective(image):
    """
    Warps the image to a canonical 2000x3000 view based on 4 corner anchors.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    # Preprocess for anchor detection
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                   cv2.THRESH_BINARY_INV, 11, 2)
                                   
    rect = detect_anchors(thresh)
    
    if rect is None:
        print("Anchors not found. Using full image.")
        return cv2.resize(image, (2000, 3000))
        
    (tl, tr, br, bl) = rect
    
    # Target dimensions
    width = 2000
    height = 3000
    
    dst = np.array([
        [0, 0],
        [width - 1, 0],
        [width - 1, height - 1],
        [0, height - 1]], dtype="float32")
        
    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(image, M, (width, height))
    
    return warped
