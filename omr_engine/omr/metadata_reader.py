import cv2
import numpy as np
from omr.detect_bubbles import detect_all_bubbles

# Default Configuration - User Adjustable
METADATA_CONFIG = {
    # Method Selection
    "USE_FULL_IMAGE_GRID": True, # If True, assumes crop is perfect and applies N*M grid directly. Skips bubble detection geometry.

    # Preprocessing / Adaptive Threshold
    "ADAPTIVE_BLOCK_SIZE": 15,
    "ADAPTIVE_C": 1, # Kept user's tweaked value
    "BLUR_KERNEL": (5, 5),
    
    # Row Clustering (Y-Axis) - Only used if USE_FULL_IMAGE_GRID is False
    "ROW_CLUSTER_GAP_THRESHOLD_RATIO": 0.2, 
    "MAX_ROWS_TO_KEEP": 10, 
    
    # Cell Sampling (ROI)
    # Tighter centered sampling to avoid border artifacts
    "CELL_SAMPLE_X_START": 0.2, 
    "CELL_SAMPLE_X_END": 0.8,
    "CELL_SAMPLE_Y_START": 0.2,
    "CELL_SAMPLE_Y_END": 0.8,
    
    # Dynamic Thresholding (Otsu)
    "OTSU_MIN_THRESH": 0.15, # Lowered slightly
    "OTSU_MAX_THRESH": 0.7,
    "FALLBACK_THRESH": 0.4 
}

def extract_digits_from_grid(img_path_or_array, num_columns, grid_rows=10, config=None):
    """
    Extracts digits from a metadata grid (Roll Number or Paper Code).
    """
    cfg = METADATA_CONFIG.copy()
    if config:
        cfg.update(config)

    # 1. Load and Preprocess
    if isinstance(img_path_or_array, str):
        img = cv2.imread(img_path_or_array)
    else:
        img = img_path_or_array

    if img is None:
        raise ValueError("Could not load image")

    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
        
    # Adaptive thresholding
    blurred = cv2.GaussianBlur(gray, cfg["BLUR_KERNEL"], 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, cfg["ADAPTIVE_BLOCK_SIZE"], cfg["ADAPTIVE_C"])

    # Geometry Determination
    if cfg["USE_FULL_IMAGE_GRID"]:
        # Direct Mapping: Use full image dimensions
        min_x, min_y = 0, 0
        max_y, max_x = thresh.shape # shape is H, W
        grid_w = max_x
        grid_h = max_y
    else:
        # Classical Bubble Detection & Clustering
        bubbles = detect_all_bubbles(thresh)
        if not bubbles: return "?" * num_columns

        bubbles_y = sorted(bubbles, key=lambda b: b[1] + b[3]/2)
        if len(bubbles_y) > 0:
            med_h = np.median([b[3] for b in bubbles_y])
            rows = []
            current_row = [bubbles_y[0]]
            for i in range(1, len(bubbles_y)):
                prev = bubbles_y[i-1]
                curr = bubbles_y[i]
                prev_cy = prev[1] + prev[3]/2
                curr_cy = curr[1] + curr[3]/2
                if abs(curr_cy - prev_cy) < med_h * cfg["ROW_CLUSTER_GAP_THRESHOLD_RATIO"]:
                    current_row.append(curr)
                else:
                    rows.append(current_row)
                    current_row = [curr]
            rows.append(current_row)
            if len(rows) > grid_rows:
                rows = rows[-grid_rows:]
            bubbles = [b for r in rows for b in r]

        min_x = min(b[0] for b in bubbles)
        max_x = max(b[0] + b[2] for b in bubbles)
        min_y = min(b[1] for b in bubbles)
        max_y = max(b[1] + b[3] for b in bubbles)
        grid_w = max_x - min_x
        grid_h = max_y - min_y

    if grid_w < 1: grid_w = 1
    if grid_h < 1: grid_h = 1
    
    col_width = grid_w / num_columns
    row_height = grid_h / grid_rows
    
    detected_digits = []

    # Iterate over VIRTUAL columns and rows
    # First Pass: Collect all fill ratios
    cell_ratios = []
    cell_data = [] 
    
    for c in range(num_columns):
        c_x_start = min_x + c * col_width
        col_vals = []
        for r in range(grid_rows):
            r_y_start = min_y + r * row_height
            
            # Sample Box
            sx_start = int(c_x_start + col_width * cfg["CELL_SAMPLE_X_START"])
            sx_end = int(c_x_start + col_width * cfg["CELL_SAMPLE_X_END"])
            sy_start = int(r_y_start + row_height * cfg["CELL_SAMPLE_Y_START"])
            sy_end = int(r_y_start + row_height * cfg["CELL_SAMPLE_Y_END"])
            
            # Clamp
            sx_start = max(0, min(thresh.shape[1], sx_start))
            sx_end = max(0, min(thresh.shape[1], sx_end))
            sy_start = max(0, min(thresh.shape[0], sy_start))
            sy_end = max(0, min(thresh.shape[0], sy_end))
            
            val = 0.0
            roi = thresh[sy_start:sy_end, sx_start:sx_end]
            if roi.size > 0:
                filled = cv2.countNonZero(roi)
                total = roi.shape[0] * roi.shape[1]
                val = filled / total if total > 0 else 0
                
            cell_ratios.append(val)
            col_vals.append(val)
        cell_data.append(col_vals)

    # Dynamic Thresholding using Otsu (or fallback if disabled/failed)
    dynamic_thresh = cfg["FALLBACK_THRESH"]
    if cell_ratios:
        r_uint8 = np.array([min(255, r * 255) for r in cell_ratios], dtype=np.uint8)
        otsu_val, _ = cv2.threshold(r_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dynamic_thresh = otsu_val / 255.0
        
        # Safety Clamps
        if dynamic_thresh < cfg["OTSU_MIN_THRESH"]: dynamic_thresh = cfg["OTSU_MIN_THRESH"]
        if dynamic_thresh > cfg["OTSU_MAX_THRESH"]: dynamic_thresh = cfg["OTSU_MAX_THRESH"]

    # Second Pass: Assign digits
    detected_digits = []
    for c in range(num_columns):
        best_row = -1
        max_fill = -1
        col_vals = cell_data[c]
        
        for r, val in enumerate(col_vals):
            if val > max_fill:
                max_fill = val
                best_row = r
        
        if max_fill >= dynamic_thresh:
            if best_row == 9:
                detected_digits.append("0")
            else:
                detected_digits.append(str(best_row + 1))
        else:
            detected_digits.append("?")
            
    return "".join(detected_digits)

def extract_digits_from_grid_debug(img_path_or_array, num_columns, grid_rows=10, debug_name="debug", debug_path=None, config=None):
    """
    Same as above but saves debug images.
    """
    cfg = METADATA_CONFIG.copy()
    if config:
        cfg.update(config)

    if isinstance(img_path_or_array, str):
        img = cv2.imread(img_path_or_array)
        if debug_path is None:
            debug_path = img_path_or_array + "_debug.png"
    else:
        img = img_path_or_array
        if debug_path is None:
            debug_path = f"debug_{debug_name}.png"

    if img is None: return "?" * num_columns
    
    debug_img = img.copy()
    if len(debug_img.shape) == 2:
        debug_img = cv2.cvtColor(debug_img, cv2.COLOR_GRAY2BGR)

    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
        
    blurred = cv2.GaussianBlur(gray, cfg["BLUR_KERNEL"], 0)
    thresh = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV, cfg["ADAPTIVE_BLOCK_SIZE"], cfg["ADAPTIVE_C"])
    
    # cv2.imwrite(debug_path.replace(".png", "_thresh.png"), thresh)

    # Geometry Determination
    if cfg["USE_FULL_IMAGE_GRID"]:
        # Direct Mapping: Use full image dimensions
        min_x, min_y = 0, 0
        max_y, max_x = thresh.shape # shape is H, W
        grid_w = max_x
        grid_h = max_y
    else:
        # Classical Bubble Detection
        bubbles = detect_all_bubbles(thresh)
        for b in bubbles:
            x, y, w, h = b
            cv2.rectangle(debug_img, (x, y), (x+w, y+h), (255, 0, 0), 1)
            
        if not bubbles:
            cv2.imwrite(debug_path, debug_img)
            return "?" * num_columns

        bubbles_y = sorted(bubbles, key=lambda b: b[1] + b[3]/2)
        if len(bubbles_y) > 0:
            med_h = np.median([b[3] for b in bubbles_y])
            rows = []
            current_row = [bubbles_y[0]]
            for i in range(1, len(bubbles_y)):
                prev = bubbles_y[i-1]
                curr = bubbles_y[i]
                prev_cy = prev[1] + prev[3]/2
                curr_cy = curr[1] + curr[3]/2
                if abs(curr_cy - prev_cy) < med_h * cfg["ROW_CLUSTER_GAP_THRESHOLD_RATIO"]:
                    current_row.append(curr)
                else:
                    rows.append(current_row)
                    current_row = [curr]
            rows.append(current_row)
            if len(rows) > grid_rows:
                rows = rows[-grid_rows:] # Take last N
            bubbles = [b for r in rows for b in r]

        min_x = min(b[0] for b in bubbles)
        max_x = max(b[0] + b[2] for b in bubbles)
        min_y = min(b[1] for b in bubbles)
        max_y = max(b[1] + b[3] for b in bubbles)
        grid_w = max_x - min_x
        grid_h = max_y - min_y

    cv2.rectangle(debug_img, (min_x, min_y), (max_x, max_y), (0, 0, 255), 2)
    
    if grid_w < 1: grid_w = 1
    if grid_h < 1: grid_h = 1
    
    col_width = grid_w / num_columns
    row_height = grid_h / grid_rows
    
    # First Pass: Collect all fill ratios
    cell_ratios = []
    cell_rects = [] 
    col_data_debug = []
    
    for c in range(num_columns):
        c_x_start = min_x + c * col_width
        col_vals = []
        for r in range(grid_rows):
            r_y_start = min_y + r * row_height
            
            sx_start = int(c_x_start + col_width * cfg["CELL_SAMPLE_X_START"])
            sx_end = int(c_x_start + col_width * cfg["CELL_SAMPLE_X_END"])
            sy_start = int(r_y_start + row_height * cfg["CELL_SAMPLE_Y_START"])
            sy_end = int(r_y_start + row_height * cfg["CELL_SAMPLE_Y_END"])
            
            # Clamp
            sx_start = max(0, min(thresh.shape[1], sx_start))
            sx_end = max(0, min(thresh.shape[1], sx_end))
            sy_start = max(0, min(thresh.shape[0], sy_start))
            sy_end = max(0, min(thresh.shape[0], sy_end))
            
            val = 0.0
            roi = thresh[sy_start:sy_end, sx_start:sx_end]
            if roi.size > 0:
                filled = cv2.countNonZero(roi)
                total = roi.shape[0] * roi.shape[1]
                val = filled / total if total > 0 else 0
                
            cell_ratios.append(val)
            col_vals.append((val, (sx_start, sy_start, sx_end, sy_end)))
            
        col_data_debug.append(col_vals)
        
    # Otsu
    dynamic_thresh = cfg["FALLBACK_THRESH"]
    if cell_ratios:
        r_uint8 = np.array([min(255, r * 255) for r in cell_ratios], dtype=np.uint8)
        otsu_val, _ = cv2.threshold(r_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        dynamic_thresh = otsu_val / 255.0
        if dynamic_thresh < cfg["OTSU_MIN_THRESH"]: dynamic_thresh = cfg["OTSU_MIN_THRESH"]
        if dynamic_thresh > cfg["OTSU_MAX_THRESH"]: dynamic_thresh = cfg["OTSU_MAX_THRESH"]
        
    cv2.putText(debug_img, f"Thresh: {dynamic_thresh:.2f}", (min_x, min_y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

    detected_digits = []
    
    for c in range(num_columns):
        c_x_start = min_x + c * col_width
        cv2.line(debug_img, (int(c_x_start), min_y), (int(c_x_start), max_y), (0, 255, 255), 1)
        
        best_row = -1
        max_fill = -1
        best_roi_rect = None
        
        col_vals = col_data_debug[c]
        
        for r, (val, rect) in enumerate(col_vals):
            sx_start, sy_start, sx_end, sy_end = rect
            
            color = (200, 200, 200)
            if val >= dynamic_thresh: color = (0, 100, 255) 
            cv2.rectangle(debug_img, (sx_start, sy_start), (sx_end, sy_end), color, 1)
            
            cv2.putText(debug_img, f"{val:.2f}", (sx_start, sy_start-2), cv2.FONT_HERSHEY_SIMPLEX, 0.2, (0, 100, 255), 1)

            if val > max_fill:
                max_fill = val
                best_row = r
                best_roi_rect = rect

        if best_row != -1 and max_fill >= dynamic_thresh:
            if best_row == 9:
                digit = '0'
            else:
                digit = str(best_row + 1)
            detected_digits.append(digit)
            
            if best_roi_rect:
                cv2.rectangle(debug_img, (best_roi_rect[0], best_roi_rect[1]), (best_roi_rect[2], best_roi_rect[3]), (0, 255, 0), 2)
                cv2.putText(debug_img, digit, (best_roi_rect[0], best_roi_rect[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        else:
            detected_digits.append("?")

    cv2.imwrite(debug_path, debug_img)
    return "".join(detected_digits)

def extract_series_from_grid(img_array, num_options=6, debug_path=None, enhanced_path=None, config=None):
    """
    Extracts a large single Series character (A, B, C, D, E, F) using shape heuristics.
    
    Logic:
    1. Preprocess (Threshold/Morphology) to isolate the character.
    2. Zero or Two Holes -> C or B uniquely.
    3. One Hole -> A or D. Distinguish by width profile.
    
    Args:
        img_array: Numpy array of the Series zone.
        debug_path: Path to save debug visualization.
        enhanced_path: Path to save the intermediate enhanced image used for detection.
        
    Returns:
        str: Detected character (A, B, C, D, E, F) or '?'.
    """
    cfg = METADATA_CONFIG.copy()
    if config:
        cfg.update(config)

    if img_array is None or img_array.size == 0:
        return "?"

    # Prepare Debug Image
    debug_img = None
    if debug_path:
        if len(img_array.shape) == 2:
            debug_img = cv2.cvtColor(img_array, cv2.COLOR_GRAY2BGR)
        else:
            debug_img = img_array.copy()

    def preprocess_enhanced(img_arr):
        # User requested: "Invert, enhance black, flatten background, increase contrast, remove dust"
        # Strategy for Noisy Images:
        # 1. Illumination Flattening (Crucial for whitening uneven background)
        # 2. Invert (Ink becomes white)
        # 3. Contrast Stretching
        # 4. Stroke Enhancement (Dilate)
        
        if len(img_arr.shape) == 3:
            gray = cv2.cvtColor(img_arr, cv2.COLOR_BGR2GRAY)
        else:
            gray = img_arr
            
        # 1. Illumination Flattening (Whiten Background)
        # Use large median blur to estimate background
        k_size = 45 
        if min(gray.shape) < 100: k_size = 15
        bg = cv2.medianBlur(gray, k_size | 1)
        flat = cv2.divide(gray, bg, scale=255)
        
        # 2. Invert (Ink -> White, Paper -> Black)
        # We work better with "Bright signal" in detection
        inverted = cv2.bitwise_not(flat)
        
        # 3. Enhance Contrast (Clip black noise, boost white ink)
        # Clip intensities < 50 to 0 (remove faint noise)
        # Clip intensities > 150 to 255 (saturate ink)
        # This acts as a soft threshold
        norm = cv2.normalize(inverted, None, 0, 255, cv2.NORM_MINMAX)
        _, high_contrast = cv2.threshold(norm, 50, 255, cv2.THRESH_TOZERO)
        
        # 4. Denoise (Remove speckles)
        denoised = cv2.medianBlur(high_contrast, 3)
        
        # 5. Binarize (Otsu is usually effectively on high contrast inverted)
        _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # 6. Enhance Strokes (Dilate white regions)
        # "Enhance black regions" in original means "Make ink thicker"
        # Since we inverted, ink is white -> Dilate
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        thick = cv2.dilate(thresh, kernel, iterations=1)
        
        # 7. Clean Residue (Morph Open to remove small connections)
        # Be careful not to break the letter
        clean = cv2.morphologyEx(thick, cv2.MORPH_OPEN, kernel)
        
        # 8. Filter Small Noise
        num, labels, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
        final_mask = np.zeros_like(clean)
        
        # Keep largest component that is not the whole image
        # Or just filter by area
        h, w = clean.shape
        img_area = h * w
        
        valid_components = []
        for i in range(1, num):
            area = stats[i, cv2.CC_STAT_AREA]
            if area > 20 and area < 0.9 * img_area: # Ignore tiny noise and massive borders
                valid_components.append((i, area))
                
        # If we have components, keep them
        if valid_components:
             for idx, area in valid_components:
                 final_mask[labels == idx] = 255
        else:
             final_mask = clean # Fallback
                
        return final_mask

    def preprocess_fallback(img_arr):
        # Proven simple pipeline
        if len(img_arr.shape) == 3:
            gray = cv2.cvtColor(img_arr, cv2.COLOR_BGR2GRAY)
        else:
            gray = img_arr
        norm = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
        thresh = cv2.adaptiveThreshold(norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 31, 5)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        return thresh

    def analyze_contours(thresh_img):
        contours, hierarchy = cv2.findContours(thresh_img, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        if not contours: return "?", None, None
        
        # Filter tiny noise first
        valid_cnts = [c for c in contours if cv2.contourArea(c) > 30]
        if not valid_cnts: return "?", None, None
        
        sorted_cnts = sorted(valid_cnts, key=cv2.contourArea, reverse=True)
        main_cnt = sorted_cnts[0]
        
        # Identify main_cnt index in original list for hierarchy
        main_idx = -1
        for i, c in enumerate(contours):
            if np.array_equal(c, main_cnt):
                main_idx = i
                break
                
        # Count holes (Children > 5px)
        holes = 0
        if main_idx != -1 and hierarchy[0][main_idx][2] != -1:
             c_idx = hierarchy[0][main_idx][2]
             while c_idx != -1:
                 if cv2.contourArea(contours[c_idx]) > 5:
                     holes += 1
                 c_idx = hierarchy[0][c_idx][0]
                 
        return "FOUND", main_cnt, holes

    # --- Execution Logic ---
    thresh = preprocess_enhanced(img_array)
    
    # Save the "edited" image if requested
    if enhanced_path:
        cv2.imwrite(enhanced_path, thresh)
        
    status, main_cnt, holes = analyze_contours(thresh)
    
    if status == "?":
        # Retry with fallback
        thresh = preprocess_fallback(img_array)
        status, main_cnt, holes = analyze_contours(thresh)
        
    if status == "?":
        if debug_img is not None:
             cv2.putText(debug_img, "? (No Cnt)", (5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
             cv2.imwrite(debug_path, debug_img)
        return "?"

    # Continue with Geometry Analysis using 'thresh' and 'main_cnt'
    # 4. Geometry Analysis (Existing logic reused)
    x, y, w, h = cv2.boundingRect(main_cnt)
    
    # Draw contour on debug
    if debug_img is not None:
        cv2.drawContours(debug_img, [main_cnt], -1, (0, 255, 0), 1)
        cv2.rectangle(debug_img, (x, y), (x+w, y+h), (255, 0, 0), 1)

    # Crop the character mask
    char_mask = thresh[y:y+h, x:x+w]
    roi_area = cv2.countNonZero(char_mask)
    
    # ... Rest of existing logic ...
    
    # 1. Width Profile (Taper)
    mid_y = h // 2
    row_25 = char_mask[int(h*0.25), :]
    row_75 = char_mask[int(h*0.75), :]
    
    def get_row_width(row):
        indices = np.where(row > 0)[0]
        if indices.size > 0:
            return indices[-1] - indices[0]
        return 0
        
    w_top = get_row_width(row_25)
    w_bottom = get_row_width(row_75)
    
    taper_ratio = w_top / w_bottom if w_bottom > 0 else 1.0
    
    # 2. Symmetry / Mass Distribution (Left vs Right)
    left_half = char_mask[:, :w//2]
    right_half = char_mask[:, w//2:]
    
    left_pixels = cv2.countNonZero(left_half)
    right_pixels = cv2.countNonZero(right_half)
    
    # Ratio: Left / Total
    left_ratio = left_pixels / roi_area if roi_area > 0 else 0.5
    left_mass = left_pixels
    right_mass = right_pixels

    # 3. Stroke Profile (Horizontal bars for E vs F)
    proj_h = np.sum(char_mask > 0, axis=1)
    
    # Define bar regions
    top_bar = np.mean(proj_h[:h//4]) if h > 4 else 0
    # mid_bar = np.mean(proj_h[h//2 - 3:h//2 + 3]) if h > 6 else 0 # Danger of indexing OOB if small
    # Safer mid slice
    mid_slice_start = max(0, h//2 - 3)
    mid_slice_end = min(h, h//2 + 3)
    mid_bar = np.mean(proj_h[mid_slice_start:mid_slice_end]) if mid_slice_end > mid_slice_start else 0
    
    bot_bar = np.mean(proj_h[3*h//4:]) if h > 4 else 0

    detected_char = "?"

    if holes == 2:
        detected_char = "B"

    elif holes == 1:
        # A vs D
        if taper_ratio < 0.75 and 0.4 <= left_ratio <= 0.6:
            detected_char = "A"
        else:
            detected_char = "D"

    elif holes == 0:
        # A (Filled) vs C vs E vs F
        
        # 1. Check for C (Strong Asymmetry - Left Heavy)
        mass_diff = abs(left_mass - right_mass)
        if mass_diff > 0.2 * roi_area:
             if left_mass > right_mass:
                 detected_char = "C"
             else:
                 # Right heavy? Maybe D?
                 detected_char = "C" # Fallback to C if asymmetric
        
        
        # 1. Symmetry Check -> A
        # A is the only 0-hole letter in A-F that is horizontally symmetric.
        # ALLOWANCE: mass_diff < 0.2 means roughly balanced.
        if mass_diff < 0.2 * roi_area:
            detected_char = "A"
            
        # 2. Taper Check -> A (Secondary)
        elif taper_ratio < 0.65:
            detected_char = "A"
            
        else:
            # Asymmetric (Left Heavy): C, E, F
            
            # C vs E/F
            # User proposed: C has huge asymmetry (> 0.4). E/F have moderate?
            # Or use Stroke Density.
            
            # C: Curved. 
            # E: 3 Bars. 
            # F: 2 Bars.
            
            # Simple fallback for C based on user's hint:
            # "If abs(left - right) > 0.4 * roi_area: C"
            if mass_diff > 0.22 * roi_area:
                 detected_char = "C"
            else:
                 # E vs F
                 if bot_bar > mid_bar * 0.6:
                     detected_char = "E"
                 else:
                     detected_char = "F"
                     
    # Special overrides
    if detected_char == "?" and taper_ratio < 0.6:
        detected_char = "A"

    if debug_img is not None:
         # Write stats
         cv2.putText(debug_img, f"Char: {detected_char} H:{holes}", (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
         cv2.putText(debug_img, f"Taper: {taper_ratio:.2f}", (5, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 0), 1)
         cv2.putText(debug_img, f"MassDiff: {abs(left_mass-right_mass)/roi_area:.2f}", (5, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 0, 0), 1)
         
         cv2.imwrite(debug_path, debug_img)

    return detected_char


def get_roll_number(img_path):
    return extract_digits_from_grid_debug(img_path, num_columns=4, debug_name="roll")

def get_paper_code(img_path):
    return extract_digits_from_grid_debug(img_path, num_columns=5, debug_name="paper")
