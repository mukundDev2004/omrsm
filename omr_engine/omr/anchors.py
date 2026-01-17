import cv2
import numpy as np

def detect_anchors(thresh):
    """
    Detects the 4 corner square anchors.
    Returns a list of 4 points [(x,y), ...] or None.
    """
    cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    anchors = []
    h, w = thresh.shape
    min_area = w * h * 0.0001 # Small squares
    
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area: continue
        
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.04 * peri, True)
        
        # Check if square (4 vertices)
        if len(approx) == 4:
            (x, y, w_box, h_box) = cv2.boundingRect(approx)
            ar = w_box / float(h_box)
            if 0.8 <= ar <= 1.2:
                anchors.append(c)
                
    # We expect 4 anchors.
    anchors = sorted(anchors, key=cv2.contourArea, reverse=True)[:4]
    
    if len(anchors) != 4:
        print(f"Warning: Found {len(anchors)} anchors. Expected 4.")
        if len(anchors) < 4: return None
        
    # Get centers
    terminals = []
    for c in anchors:
        M = cv2.moments(c)
        if M["m00"] != 0:
            cX = int(M["m10"] / M["m00"])
            cY = int(M["m01"] / M["m00"])
            terminals.append([cX, cY])
            
    # Sort into TL, TR, BR, BL order
    terminals = np.array(terminals)
    s = terminals.sum(axis=1)
    rect = np.zeros((4, 2), dtype="float32")
    
    rect[0] = terminals[np.argmin(s)] # TL
    rect[2] = terminals[np.argmax(s)] # BR
    
    diff = np.diff(terminals, axis=1)
    rect[1] = terminals[np.argmin(diff)] # TR
    rect[3] = terminals[np.argmax(diff)] # BL
    
    return rect
