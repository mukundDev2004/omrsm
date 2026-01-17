import cv2
import numpy as np
from omr.geometry_lock import get_locked_grid

def parse_smart_grid(thresh, img_crop):
    """
    Parses using 'Geometry Lock' (Printed Grid Lines).
    
    Args:
        thresh (np.array): Thresholded image for CHECKING ANSWERS (white bubbles).
        img_crop (np.array): Original Grayscale/Color crop for DETECTING LINES.

    Returns:
        dict: Answers map.
        list: Grid cells for visualization.
    """
    # 1. Get Locked Grid Structure from printed lines
    grid_map, debug_cells, _, _ = get_locked_grid(img_crop)
    
    answers = {}
    
    # 2. Evaluate Answers with Two-Pass Logic
    # Pass 1: Collect all fill ratios
    all_fill_ratios = []
    q_data_map = {}
    
    for q_num in range(1, 101):
        s_num = str(q_num)
        if s_num not in grid_map:
            q_data_map[s_num] = {"error": "missing_grid", "ratios": []}
            continue
            
        options = grid_map[s_num]
        ratios = []
        for i, (bx, by, bw, bh) in enumerate(options):
            h, w = thresh.shape[:2]
            bx = max(0, min(w-1, bx))
            by = max(0, min(h-1, by))
            bw = min(bw, w-bx)
            bh = min(bh, h-by)
            
            roi = thresh[by:by+bh, bx:bx+bw]
            if roi.size == 0:
                ratios.append(0)
                continue
                
            filled = cv2.countNonZero(roi)
            total = bw * bh
            ratio = filled / total if total > 0 else 0
            ratios.append(ratio)
            all_fill_ratios.append(ratio)
            
        q_data_map[s_num] = {"error": None, "ratios": ratios}

    # Calculate Dynamic Threshold using Otsu's approximation
    dynamic_threshold = 0.25 # Fallback
    if all_fill_ratios:
        # Convert to 0-255 scale for Otsu
        ratios_uint8 = np.array([r * 255 for r in all_fill_ratios], dtype=np.uint8)
        # Use Otsu's
        otsu_thresh, _ = cv2.threshold(ratios_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dynamic_threshold = otsu_thresh / 255.0
        
        # Safety Clamps
        # If threshold is too low (empty sheet?), clamp it
        if dynamic_threshold < 0.15: dynamic_threshold = 0.15
        # If too high (very dark?), clamp it
        if dynamic_threshold > 0.6: dynamic_threshold = 0.6
        
        print(f"[Smart Parser] Dynamic Threshold: {dynamic_threshold:.3f} (Otsu)")

    # Pass 2: Assign Answers
    for q_num in range(1, 101):
        s_num = str(q_num)
        data = q_data_map[s_num]
        
        if data["error"]:
            answers[s_num] = {"value": None, "error": data["error"]}
            continue
            
        ratios = data["ratios"]
        if not ratios:
            answers[s_num] = {"value": None, "error": "empty_grid"}
            continue
            
        max_fill = max(ratios)
        best_idx = ratios.index(max_fill)
        
        final_val = None
        error = None
        
        if max_fill > dynamic_threshold:
            # Check for duplicates
            dups = [r for r in ratios if r > dynamic_threshold]
            if len(dups) > 1:
                # Ambiguity check: Is the best one significantly better?
                # e.g. 0.9 vs 0.3 (both > 0.25). 
                # If secondary is also high, it's multiple.
                # Simple logic for now: Strict count.
                error = "multiple_marks"
            else:
                final_val = chr(ord('a') + best_idx)
        else:
            error = "empty"
            
        answers[s_num] = {"value": final_val, "error": error}

    # Re-iterate debug_cells to add "is_marked"
    final_debug_cells = []
    # Grid map does not preserve order easily to map back to flat list without key
    # But 'debug_cells' list from geometry_lock has 'label' like "1a"
    
    for cell in debug_cells:
        label = cell["label"] 
        # label "1a" -> q=1, opt=a
        opt_char = label[-1]
        q_key = label[:-1]
        
        is_marked = False
        
        # We can look up the ratio from q_data_map to be precise
        if q_key in q_data_map:
            ratios = q_data_map[q_key]["ratios"]
            # Convert opt_char to index
            if 'a' <= opt_char <= 'e' and ratios:
                idx = ord(opt_char) - ord('a')
                if 0 <= idx < len(ratios):
                    if ratios[idx] > dynamic_threshold:
                        is_marked = True
                        
        cell["is_marked"] = is_marked
        final_debug_cells.append(cell)
            
    return answers, final_debug_cells
