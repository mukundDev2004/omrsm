import cv2
import numpy as np

def detect_horizontal_dividers(norm):
    """
    Detects thick horizontal structural lines to separate zones.
    """
    gray = cv2.cvtColor(norm, cv2.COLOR_BGR2GRAY)
    
    # Adaptive threshold to get binary image
    # Inverted: Background=0, Text/Lines=255
    bw = cv2.adaptiveThreshold(
        gray, 255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY_INV,
        25, 15
    )
    
    # Morphological Open with a very wide, thin kernel
    # This keeps only long horizontal lines, killing text
    h, w = norm.shape[:2]
    kernel_width = w // 5 # Enough to cross the "Gap"
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 3))
    
    lines = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kernel, iterations=1)
    
    # Dilate slightly to connect broken segments
    lines = cv2.dilate(lines, None, iterations=2)
    
    return lines

def find_divider_ys(lines_img):
    """
    Finds the Y-coordinates of the major horizontal separators.
    """
    # Project onto Y-axis
    projection = np.sum(lines_img, axis=1) # Sum of pixels in each row
    
    # Threshold: Row must have significant "line" content
    # If a row is fully white (255) for width W, sum is 255*W
    max_val = np.max(projection)
    if max_val == 0:
        return []
        
    threshold = max_val * 0.3 # 30% of max line width
        
    raw_ys = np.where(projection > threshold)[0]
    
    # Ignore lines at the very top (edge noise / printer margins)
    lines_h, lines_w = lines_img.shape[:2]
    ys = [y for y in raw_ys if y > lines_h * 0.05]
    
    if len(ys) == 0:
        return []

    # Cluster Y-values (lines correspond to a block of thick pixels)
    dividers = []
    current_cluster = [ys[0]]
    
    for y in ys[1:]:
        if y - current_cluster[-1] <= 10: # 10px proximity
            current_cluster.append(y)
        else:
            dividers.append(int(np.mean(current_cluster)))
            current_cluster = [y]
            
    dividers.append(int(np.mean(current_cluster)))
    return dividers

def extract_structural_zones(norm):
    """
    Splits the normalized image into Header, Answers, and Footer
    based on detected lines.
    """
    lines_img = detect_horizontal_dividers(norm)
    dividers = find_divider_ys(lines_img)
    
    h, w = norm.shape[:2]
    
    # We expect at least one major divider between Header and Answer
    # And typically one below Answer before Footer
    
    # Logic:
    # 1. Header End = First major divider
    # 2. Answer End = Second major divider (or last structure if only 2)
    
    # Smarter Segment Selection
    print(f"  [Debug] Image Height: {h}, Detected Dividers: {dividers}")
    
    # Header End: The LOWEST detected line in the top 40% of the page.
    header_candidates = [y for y in dividers if y < h * 0.40]
    
    if header_candidates:
        header_end = max(header_candidates)
        print(f"  [Debug] Selected Header End: {header_end}")
    else:
        print("Warning: No distinct header divider found. Using fallback.")
        return extract_fallback_zones(norm)
        
    # Footer Start: The HIGHEST detected line in the bottom 35% of the page.
    # Relaxed to 65% because mobile warps might pull the footer up, or the sheet format varies.
    footer_candidates = [y for y in dividers if y > h * 0.65]
    
    if footer_candidates:
        footer_start = min(footer_candidates)
        print(f"  [Debug] Selected Footer Start: {footer_start}")
    else:
        # Fallback to last divider if it's in the bottom half?
        # Or just fixed ratio
        print("  [Debug] No footer divider found > 80%. Using 92% fallback.")
        footer_start = int(h * 0.92) 
        
    # Safety Check: Ensure valid answer region height
    if (footer_start - header_end) < h * 0.3:
        print(f"Warning: Detected answer region too small ({header_end} to {footer_start}).")
        return extract_fallback_zones(norm)

    zones = {
        "header": norm[0:header_end, :],
        "answers": norm[header_end:footer_start, :],
        "footer": norm[footer_start:, :]
    }
    
    return zones

def extract_fallback_zones(norm):
    """
    Fallback if structure detection fails.
    """
    h, w = norm.shape[:2]
    return {
        "header": norm[0:int(h*0.30), :],
        "answers": norm[int(h*0.32):int(h*0.90), :],
        "footer": norm[int(h*0.90):, :]
    }

def split_header_zones(header_img):
    """
    Splits the Header into Metadata (Left) and Series (Center/Right).
    Using simple geometry since normalization is reliable.
    """
    h, w = header_img.shape[:2]
    
    # Split at 45% width
    split_x = int(w * 0.45)
    
    meta_zone = header_img[:, :split_x]
    
    # Series zone: 45% to 80% (Ignore far right margin)
    series_end = int(w * 0.80)
    series_zone = header_img[:, split_x:series_end]
    
    return meta_zone, series_zone
