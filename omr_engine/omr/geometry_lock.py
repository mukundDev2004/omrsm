import cv2
import numpy as np

def get_locked_grid(img_crop):
    """
    STRICT CONTENT-BASED GEOMETRY LOCK
    1. Detects Global Grid Y-Bounds.
    2. Detects 4 Content Blocks via Projection (ignoring separators).
    3. Detects each row individually.
    4. Detects valid grid span (After Q# -> End of E).
    """
    h, w = img_crop.shape[:2]
    
    # --- 1. Global Grid Y-Bounds ---
    header_line_y = detect_grid_top(img_crop)
    
    # Refine Start: Lock to first Bubbles, not the line
    grid_top_y = refine_grid_start(img_crop, header_line_y)
    
    grid_bottom_y = detect_grid_bottom(img_crop, start_y=grid_top_y)
    
    print(f"[Geometry Lock] Grid Y-Range: {grid_top_y} - {grid_bottom_y} (Height: {grid_bottom_y - grid_top_y})")
    grid_img = img_crop[grid_top_y:grid_bottom_y, :]
    
    # --- 2. Vertical Segmentation (Content Blocks) ---
    # Use projection to find active columns, ignoring thin vertical lines.
    blocks = detect_content_blocks(grid_img, grid_top_y)
    
    # --- 3. Per-Row Discovery & Grid Construction ---
    grid_map = {}
    debug_cells = []
    
    block_ranges = [(1, 25), (26, 50), (51, 75), (76, 100)]
    
    for b_idx, (bx, by, bw, bh) in enumerate(blocks):
        if b_idx >= len(block_ranges): break
        start_q, end_q = block_ranges[b_idx]
        block_crop = img_crop[by:by+bh, bx:bx+bw]
        
        # A. Discover Row Y-Geometry
        rows_geometry = extract_rows(block_crop, count=25)
        
        # B. Discover X-Span (Left Edge after Q#, Right Edge at E)
        # We assume the layout (Q# vs Gap vs Options) is consistent ideally, 
        # but we can try to detect it per block relative to 'bw'.
        
        x_rel_start, x_rel_width = detect_options_span(block_crop)
        
        # Calculate column width based on this active span
        col_w = x_rel_width / 5.0
        
        for r_idx, (ry, rh) in enumerate(rows_geometry):
            q_num = start_q + r_idx
            if q_num > end_q: break
            
            # Global coordinates
            global_y = by + ry
            
            row_cells = []
            for o_idx in range(5):
                cx = bx + x_rel_start + (o_idx * col_w)
                cy = global_y
                
                rect = (int(cx), int(cy), int(col_w), int(rh))
                row_cells.append(rect)
                
                label = f"{q_num}{chr(97 + o_idx)}"
                debug_cells.append({
                    "rect": rect,
                    "label": label,
                    "is_marked": False
                })
            
            grid_map[str(q_num)] = row_cells
            
    return grid_map, debug_cells, None, None

def detect_content_blocks(img, top_offset):
    """
    Finds 4 major vertical blocks of content using horizontal projection.
    Ignores thin vertical lines (separators).
    Returns list of (x, y, w, h) in global coords.
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10)
    
    # Project columns
    proj = np.sum(bw, axis=0)
    
    # Threshold for "Active Content"
    # Bubbles/Text generate significant density.
    # Dotted lines are thin or gaps.
    threshold = 255 * (h * 0.02) # >2% pixels active
    
    active_cols = np.where(proj > threshold)[0]
    
    # Cluster active columns into Blocks
    # Merge gap if < 2% of width (small inter-char gaps)
    # Split if gap > 2% (block separator)
    if len(active_cols) == 0:
        return fallback_blocks(w, h, top_offset)

    blocks = cluster_active_regions(active_cols, gap_thresh=w*0.02)
    
    # Filter blocks: Must be substantial width (>10% of page)
    valid_blocks = []
    for (x1, x2) in blocks:
        bw_val = x2 - x1
        if bw_val > w * 0.10:
            valid_blocks.append((x1, top_offset, bw_val, h))
            
    # We expect 4.
    if len(valid_blocks) == 4:
        # Check sorting left-to-right
        valid_blocks.sort(key=lambda b: b[0])
        return valid_blocks
    
    print(f"[Geometry Lock] Found {len(valid_blocks)} blocks. Falling back.")
    return fallback_blocks(w, h, top_offset)

def fallback_blocks(w, h, top_offset):
    # Split active width into 4
    # Assume Full Width for now
    bw = w / 4.0
    blocks = []
    for i in range(4):
        blocks.append((int(i*bw), top_offset, int(bw), h))
    return blocks

def detect_options_span(block_img):
    """
    Finds the X-range of the answer grid: [Start of A] -> [End of E].
    Robust against noise using morphological vertical opening to break horizontal noise.
    """
    h, w = block_img.shape[:2]
    gray = cv2.cvtColor(block_img, cv2.COLOR_BGR2GRAY) if len(block_img.shape) == 3 else block_img
    
    # 1. Cleaner Thresholding for "content" (Bubble/Text ink)
    # Use Otsu's binarization after blurring to reduce speckle noise
    blurred = cv2.GaussianBlur(gray, (3,3), 0)
    thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    
    # 2. Morphological Opening to disconnect Q# from Option A if bridged by noise
    # We want to preserve vertical structures (digits, circles) but break thin horizontal bridges.
    k_v = int(h * 0.05) # ~5% height vertical kernel? Maybe too big.
    # Actually, a simple Rect(3,3) or (5,5) might be enough to kill speckles.
    # Let's use a vertical kernel to keep the columns intact.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, 3))
    clean_bw = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    
    # 3. Vertical Projection
    proj = np.sum(clean_bw, axis=0)
    
    # Dynamic Threshold: 5% of max peak, or just >0?
    # Used 5% of height before. Let's use 10% of max projection to ignore faint noise.
    max_val = np.max(proj)
    if max_val == 0:
        return int(w * 0.18), int(w * 0.82)
        
    threshold = max_val * 0.10
    active_cols = np.where(proj > threshold)[0]
    
    # 4. Cluster active regions
    clusters = cluster_active_regions(active_cols, gap_thresh=w*0.01)
    
    # 5. Logic: Finding [Q#] ... [Options]
    # We expect a separation gap roughly around 15-25% of width.
    
    # Find the largest gap that is in the "Left Half".
    # Candidate gaps are between clusters.
    
    best_split_idx = -1
    max_gap_score = -1
    
    for i in range(len(clusters)-1):
        c_curr = clusters[i]
        c_next = clusters[i+1]
        
        gap_start = c_curr[1]
        gap_end = c_next[0]
        gap_center = (gap_start + gap_end) / 2
        gap_width = gap_end - gap_start
        
        # We expect the Q#/Option split to be roughly at 15-25% width
        if 0.10 * w < gap_center < 0.35 * w:
            # Score this gap by width.
            if gap_width > max_gap_score:
                max_gap_score = gap_width
                best_split_idx = i
                
    if best_split_idx != -1:
        # We found a clear split between Q# and Options!
        grid_start = clusters[best_split_idx + 1][0]
        
        # Grid End Logic:
        # We MUST find exactly 5 distinct bubble clusters (A, B, C, D, E).
        # We must IGNORE thin vertical lines or noise that might appear between them.
        # Theoretical max width to search? Maybe until end of image.
        
        found_bubbles = 0
        grid_end = clusters[-1][1] # Default to last content
        
        # Analyze clusters starting from the first Option cluster
        option_clusters = clusters[best_split_idx + 1:]
        
        valid_clusters = []
        for c in option_clusters:
            start, end = c
            c_width = end - start
            
            # Filter: Is this a bubble column or a thin line?
            # A bubble column should be reasonably wide relative to the page.
            # Say > 2% of width?
            if c_width > w * 0.02: 
                valid_clusters.append(c)
                found_bubbles += 1
                
                if found_bubbles == 5:
                    # Found A, B, C, D, E.
                    # This cluster is 'E'. The grid ends here.
                    grid_end = end
                    break
        
        # If we found fewer than 5, we stick to the last valid content we found,
        # or just the last cluster if naive.
        # But per requirements: "Do NOT allow ... to close the row until at least 5 ... are detected."
        # If we didn't find 5, we should probably take the max extent, 
        # or maybe we fell short (image cutoff).
        
        # If we found > 5 (e.g. 6?), the loop breaks at 5, so we ignore extra trash.
        
        if found_bubbles < 5:
            print(f"[Geometry Lock] Warning: Only found {found_bubbles} bubble columns. Using max extent.")
            # If we have valid clusters, use the end of the last one
            if valid_clusters:
                grid_end = valid_clusters[-1][1]
            else:
                # Fallback to naive end
                grid_end = clusters[-1][1]

        # Sanity Check
        if grid_end > grid_start:
            # Another sanity check: Ensure width allows for 5 columns roughly
            # total_width = grid_end - grid_start
            # if total_width < (w * 0.1): # Too small?
            #     pass 
            return grid_start, (grid_end - grid_start)
            
    # Fallback: Scanned usually, but pattern failed.
    # Try hard 18% cut but look for at least some content
    print("[Geometry Lock] detect_options_span: Pattern not clear. Using fallback logic.")
    
    # Heuristic: Assume Q# takes ~15-20%.
    start = int(w * 0.18)
    
    # Ensure start is not inside a cluster?
    # Simple clamp
    
    # For width: Try to find "End of Content"
    # Ignore small noise at the far right
    end = w
    if len(active_cols) > 0:
         # Find last significant block of content
         clean_clusters = cluster_active_regions(active_cols, gap_thresh=w*0.02)
         if clean_clusters:
             # Just take the last one
             end = clean_clusters[-1][1]
             
    width = end - start
    if width <= 0: width = int(w * 0.8) # Total fail safe
             
    return start, width

def cluster_active_regions(cols, gap_thresh):
    if len(cols) == 0: return []
    clusters = []
    start = cols[0]
    prev = cols[0]
    
    for c in cols[1:]:
        if c - prev > gap_thresh:
            clusters.append((start, prev))
            start = c
        prev = c
    clusters.append((start, prev))
    return clusters

def detect_grid_top(img):
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10)
    k_w = int(w * 0.5)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 1))
    lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)
    proj = np.sum(lines, axis=1)
    start_search = int(h * 0.02)
    
    # Dynamic Threshold based on image stats
    # We want significant lines only.
    mean_val = np.mean(proj)
    std_val = np.std(proj)
    threshold = mean_val + (std_val * 0.7) # Relatively low bar to catch the first line
    
    # Also enforce a minimum based on width to avoid pure noise
    # Reduced from 0.8 to 0.3 to allow for broken/faint lines in noisy images
    min_thresh = 255 * (w * 0.3)
    threshold = max(threshold, min_thresh)
    
    for y in range(start_search, h):
        if proj[y] > threshold:
            return y
    return 0

def detect_grid_bottom(img, start_y):
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if len(img.shape) == 3 else img
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10)
    proj = np.sum(bw, axis=1) 
    # Peak Analysis for Robust Bottom Detection
    # 1. Smooth the projection
    window = int(h * 0.005) if int(h*0.005) > 3 else 5
    smoothed = np.convolve(proj, np.ones(window)/window, mode='same')
    
    # 2. Find Peaks (Rows)
    # Threshold for a "Peak" -> Mean + Std
    mean_val = np.mean(smoothed[start_y:]) if len(smoothed[start_y:])>0 else 0
    std_val = np.std(smoothed[start_y:]) if len(smoothed[start_y:])>0 else 0
    thresh = mean_val + (std_val * 0.1)
    
    # Scan for peaks
    peaks = []
    in_peak = False
    peak_start = 0
    
    # We only care about the area AFTER the start_y (top of grid)
    # But we scan the whole array for indices validity
    for y in range(start_y, h):
        val = smoothed[y]
        if val > thresh and not in_peak:
            in_peak = True
            peak_start = y
        elif val < thresh and in_peak:
            in_peak = False
            peak_end = y
            mid = (peak_start + peak_end) // 2
            peaks.append((peak_start, peak_end, mid))
            
    # 3. Analyze Peaks to find the "Grid Block"
    # We expect a series of ~25 peaks with regular spacing.
    if not peaks:
        return h
        
    # Heuristic: The grid is likely the largest cluster of peaks.
    # Group peaks by spacing.
    if len(peaks) < 5:
        # Too few peaks, just return the last one's end or H
        return peaks[-1][1] if peaks else h
        
    # Calculate intervals
    intervals = []
    for i in range(len(peaks)-1):
        diff = peaks[i+1][2] - peaks[i][2]
        intervals.append(diff)
        
    if not intervals:
        return peaks[-1][1]
        
    median_spacing = np.median(intervals)
    
    # Find the sequence that matches this spacing roughly
    # We want to find the LAST peak that is part of the grid structure.
    
    # Traverse backwards? Or just take the last significant peak cluster.
    # Let's verify the "Chain" of peaks.
    
    # Valid spacing range: 0.5x to 1.5x median
    last_valid_peak_idx = 0
    current_chain_len = 1
    max_chain_len = 0
    best_chain_end_idx = 0
    
    # Simple logic: detected grid is usually the dominant structure.
    # The bottom of the grid is likely the bottom of the last peak 
    # that maintains the rhythm.
    
    # Let's iterate backwards from the last peak.
    # If it fits the rhythm of the previous ones, it's valid.
    
    # Actually, simpler: finding the "cutoff" implies avoiding the footer.
    # Footer usually has different spacing or is far away.
    
    # Iterate from start, build chains.
    chains = []
    if peaks:
        current_chain = [peaks[0]]
        
        for i in range(len(peaks)-1):
            curr = peaks[i]
            nxt = peaks[i+1]
            dist = nxt[2] - curr[2]
            
            # Is dist compatible with flow?
            if 0.5 * median_spacing < dist < 1.8 * median_spacing:
                current_chain.append(nxt)
            else:
                chains.append(current_chain)
                current_chain = [nxt]
        chains.append(current_chain)
    
    # Merge Chains Logic
    # If we have [Long Chain] ... gap ... [Short Chain]
    # Check if gap is basically N * spacing.
    final_chain = []
    
    # Helper to get median of a chain
    def get_chain_spacing(chain):
        if len(chain) < 2: return median_spacing
        dists = [chain[j+1][2]-chain[j][2] for j in range(len(chain)-1)]
        return np.median(dists)

    # Start with the longest chain as the "Anchor"
    best_chain = max(chains, key=len)
    best_chain_idx = chains.index(best_chain)
    
    # Try to extend it forward
    # Look at chains after the best one
    active_chain = list(best_chain)
    
    for i in range(best_chain_idx + 1, len(chains)):
        next_chain = chains[i]
        
        # Distance from end of active to start of next
        prev_end = active_chain[-1][2]
        curr_start = next_chain[0][2]
        gap = curr_start - prev_end
        
        # How many "missing rows" fit in this gap?
        # Ideally gap should be ~spacing.
        # If gap is ~2*spacing, we missed 1 row.
        # If gap is huge (footer), we stop.
        
        # Tolerant check logic:
        # If gap is within (0.8 * spacing) to (3.5 * spacing) -> acceptable jump
        # We allow missing up to 2-3 rows if detection failed?
        if gap < 4.0 * median_spacing:
             # It's close enough. Append this chain.
             active_chain.extend(next_chain)
        else:
            # Stop, gap too big (footer or end of section)
            break
            
    grid_bottom = active_chain[-1][1]
    
    return min(h, grid_bottom + 5)

def extract_rows(block_img, count=25):
    h, w = block_img.shape[:2]
    gray = cv2.cvtColor(block_img, cv2.COLOR_BGR2GRAY) if len(block_img.shape) == 3 else block_img
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10)
    # Relaxed Kernel: 15% width instead of 60%
    # This captures broken/dashed lines in noisy images that would otherwise be wiped out.
    k_w = int(w * 0.15)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 1))
    lines_img = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel)
    line_proj = np.sum(lines_img, axis=1)
    # Relaxed from 0.3 to 0.15 to catch faint internal lines
    line_ys = np.where(line_proj > 255 * w * 0.15)[0]
    anchors = cluster_vals(line_ys, threshold=5)
    rows = []
    expected_h = h / 25.0
    all_anchors = sorted(list(set([0] + anchors + [h])))
    anchor_map = {} 
    for y in all_anchors:
        est_idx = round(y / expected_h)
        anchor_map[est_idx] = y
    sorted_indices = sorted(anchor_map.keys())
    for i in range(len(sorted_indices)-1):
        idx_start = sorted_indices[i]
        idx_end = sorted_indices[i+1]
        y_start = anchor_map[idx_start]
        y_end = anchor_map[idx_end]
        num_rows = idx_end - idx_start
        if num_rows == 0: continue
        gap_h = y_end - y_start
        step = gap_h / float(num_rows)
        for k in range(num_rows):
            abs_r = idx_start + k
            if abs_r >= count: break
            ry = y_start + (k * step)
            rows.append((int(ry), int(step)))
    return rows[:count]

def cluster_vals(vals, threshold=10):
    if len(vals) == 0: return []
    clusters = []
    curr = [vals[0]]
    for v in vals[1:]:
        if v - curr[-1] < threshold:
            curr.append(v)
        else:
            clusters.append(int(np.mean(curr)))
            curr = [v]
    clusters.append(int(np.mean(curr)))
    return clusters

def refine_grid_start(img, header_y):
    """
    Scans down from the detected header line to find the FIRST ACTUAL ROW of bubbles.
    Grid Start = Top of the first row component.
    """
    h, w = img.shape[:2]
    
    # Process strip below header
    # Limit scan to ~10% of height?
    scan_h = int(h * 0.15)
    start_y = header_y + 5 # Skip line thickness
    end_y = min(h, start_y + scan_h)
    
    strip = img[start_y:end_y, :]
    if strip.size == 0: return header_y
    
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY) if len(strip.shape) == 3 else strip
    bw = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10)
    
    # Project rows
    row_proj = np.sum(bw, axis=1)
    
    # Find active rows
    row_threshold = 255 * (w * 0.05) # >5% filled
    active_ys = np.where(row_proj > row_threshold)[0]
    
    # Use clustering to find "First Row Block"
    clusters = cluster_vals(active_ys, threshold=5)
    
    for c_center in clusters:
        # Check if this row looks like Bubble Row
        # Analyze width-wise projection at this Y
        # We expect 5 clusters of ink? Or 4 blocks x 5 bubbles?
        # Actually this is simple: Just grab the first Significant Content.
        # But we must avoid "Guide Text" (like 'Q. No') if it's printed above.
        # Assume Bubble Row has distinct periodic structure?
        
        # For now, simplest strict logic: The first significant row IS the first bubble row.
        # Because User says "Detect left edge AFTER printed Q#", implies Q# is on the same row.
        
        # We need the TOP coordinate of this row.
        # c_center is the middle. We need the start of the cluster.
        # Let's find the start Y of this cluster in active_ys.
        
        # Find min y in active_ys that belongs to this cluster
        cluster_ys = [y for y in active_ys if abs(y - c_center) < 15] # 15px radius
        if not cluster_ys: continue
        
        min_y = min(cluster_ys)
        
        # Global Y
        global_start = start_y + min_y
        print(f"[Geometry Lock] Refined Grid Start to Y={global_start} (Detected Content)")
        return global_start

    return header_y


