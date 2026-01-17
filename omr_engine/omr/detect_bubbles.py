import cv2
import numpy as np

def detect_all_bubbles(thresh):
    """
    Finds all potential bubbles in the binary image 'thresh'.
    Returns a list of (x, y, w, h) tuples.
    """
    cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bubbles = []
    
    # Heuristics for "Bubble-ness"
    # Tuned for canonical 2000x3000 image
    # Relaxed for mobile/low-res (blur spreads edges, noise shrinks them)
    min_area = 80 
    max_area = 2500
    min_ar = 0.5
    max_ar = 1.6
    
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area or area > max_area:
            continue
            
        (x, y, w, h) = cv2.boundingRect(c)
        ar = w / float(h)
        
        if min_ar <= ar <= max_ar:
            bubbles.append((x, y, w, h))
            
    # Sort top-to-bottom, left-to-right (roughly)
    # But for clustering we treat them as point cloud
    return bubbles
