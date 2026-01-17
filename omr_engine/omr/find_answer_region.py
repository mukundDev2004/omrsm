import cv2
import numpy as np

def find_answer_region(thresh):
    """
    Detects the answer grid region bounded by long horizontal lines.
    Returns (x, y, w, h) of the region corresponding to the LARGEST vertical gap.
    """
    h, w = thresh.shape

    # Relaxed Kernel: 1/8th of width instead of 1/2
    k_w = max(w // 8, 10)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 3))
    
    # Morphological Open to retain horizontal structures
    lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    lines = cv2.dilate(lines, None, iterations=2)

    cnts, _ = cv2.findContours(lines, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filter bars > 50% width
    bars = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw > w * 0.5:
            bars.append((y, bh)) # Store y and height

    # Sort top to bottom
    bars = sorted(bars, key=lambda b: b[0])
    
    # If no bars found, fallback
    if len(bars) < 2:
        # Try finding ANY lines > 30%?
        # If still fail, return None
        print(f"Warning: Found {len(bars)} horizontal bars. Need at least 2.")
        return None

    # Find the largest vertical gap between consecutive bars
    max_gap = 0
    best_region = None
    
    # Add "virtual" bars at top (0) and bottom (h) if we want to consider edge regions?
    # Usually OMR grid is strictly between physical lines. 
    # Let's stick to physical lines first.
    
    for i in range(len(bars) - 1):
        # Current bar bottom
        y1 = bars[i][0] + bars[i][1]
        # Next bar top
        y2 = bars[i+1][0]
        
        gap = y2 - y1
        if gap > max_gap:
            max_gap = gap
            best_region = (0, y1, w, gap)
            
    # Heuristic: The answer grid gap should be significant (e.g. > 10% of page height)
    if max_gap < h * 0.1:
        print("Warning: Largest gap is too small to be answer grid.")
        return None

    return best_region
