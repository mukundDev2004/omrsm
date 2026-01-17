import cv2
import numpy as np
from sklearn.cluster import DBSCAN

def find_grid_in_zone(thresh, expected_cols, label, debug_img=None):
    """
    Finds a grid with `expected_cols` in the given binary image `thresh`.
    Returns: {"value": "...", "type": "numeric", "raw_rows": N}
    """
    h, w = thresh.shape
    
    # 1. Detect All Bubbles
    cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bubbles = []
    min_area = 25 # Slightly lower to catch partials
    
    for c in cnts:
        area = cv2.contourArea(c)
        if area < min_area: continue
        
        x, y, w_box, h_box = cv2.boundingRect(c)
        ar = w_box / float(h_box)
        
        # Valid bubble aspect ratio
        if 0.5 <= ar <= 1.5:
            bubbles.append((x, y, w_box, h_box))
            
    if not bubbles:
        return {}

    # 2. Cluster by X-coordinate to find Columns
    X = np.array([[b[0]] for b in bubbles])
    if len(bubbles) < expected_cols:
         # Fallback: Not enough bubbles found to form full grid
         print(f"[{label}] Found only {len(bubbles)} bubbles, need grid of {expected_cols} cols.")
         return {}
         
    # Eps=45px to merge split columns in Roll Number (gap ~37px)
    # while keeping standard columns separated (gap ~66px)
    db = DBSCAN(eps=45, min_samples=1).fit(X) 
    
    columns = {}
    for bubble, col_id in zip(bubbles, db.labels_):
        if col_id == -1: continue # Noise
        columns.setdefault(col_id, []).append(bubble)
        
    # Sort columns by X position
    sorted_cols = sorted(columns.values(), key=lambda c: np.mean([b[0] for b in c]))
    
    # 3. Filter/Select Best Grid Candidates
    final_cols = sorted_cols

    if len(sorted_cols) > expected_cols:
        # Robust filtering: prefer columns with >= 3 bubbles
        robust_cols = [c for c in sorted_cols if len(c) >= 3] 
        
        if len(robust_cols) >= expected_cols:
             robust_cols.sort(key=lambda c: np.mean([b[0] for b in c]))
             final_cols = robust_cols[:expected_cols]
        else:
             final_cols = sorted_cols[:expected_cols]
             
    if len(final_cols) != expected_cols:
        print(f"[{label}] Warning: Using {len(final_cols)} cols (expected {expected_cols})")

    # 4. Define Grid Boundaries
    if not final_cols:
        return {}
        
    all_grid_bubbles = [b for col in final_cols for b in col]
    min_x = min(b[0] for b in all_grid_bubbles)
    max_x = max(b[0] + b[2] for b in all_grid_bubbles)
    
    # Draw logic for debug
    if debug_img is not None:
        cv2.rectangle(debug_img, (min_x, 0), (max_x, h), (0, 0, 255), 2)
        for fps in all_grid_bubbles:
            bx, by, bw, bh = fps
            cv2.rectangle(debug_img, (bx, by), (bx+bw, by+bh), (255, 0, 0), 1)

    print(f"[{label}] Grid X: {min_x} to {max_x}")

    # 5. Parse Values
    parsed_vals = []
    
    for col_idx, col in enumerate(final_cols):
        # Sort bubbles in this column by Y
        # To handle noise (extra bubbles > 10), we should strictly map best_idx
        # But for now, simple clamping works if noise is not "most filled"
        col_sorted = sorted(col, key=lambda b: b[1])
        
        best_idx = -1
        max_fill = 0
        
        for b_idx, (bx, by, bw, bh) in enumerate(col_sorted):
            roi = thresh[by:by+bh, bx:bx+bw]
            total = roi.size
            if total == 0: continue
            
            filled = cv2.countNonZero(roi)
            ratio = filled / float(total)
            
            if ratio > max_fill:
                max_fill = ratio
                best_idx = b_idx
                
        # Threshold for "Marked"
        if max_fill > 0.45: # Strict threshold
             if 0 <= best_idx <= 9:
                 val = str(best_idx + 1)
                 if val == "10": val = "0"
             else:
                 # Bubble index out of range for OMR (0-9)
                 # Treat as noise/invalid
                 val = "?"
             parsed_vals.append(val)
        else:
             parsed_vals.append("?")
             
    value_str = "".join(parsed_vals)
    
    return {
        "value": value_str,
        "type": "numeric",
        "raw_rows": 10 # Standard 0-9
    }

