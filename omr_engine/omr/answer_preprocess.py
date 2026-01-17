def clean_answers(img):
    import cv2
    import numpy as np
    
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 1. Median Blur to remove salt-and-pepper noise
    g = cv2.medianBlur(g, 5)
    
    # 2. Adaptive Threshold with stronger background rejection
    # Block size 35 (larger context for shadows), C=10 (more sensitive to faint ink)
    thresh = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY_INV, 35, 10)
                                  
    # 3. Strong Morphological Open to kill leftover small noise dots
    # User requested "Strong". A 3x3 kernel with 2 iterations or a slightly larger kernel.
    # Let's try 3x3 with 2 iterations to really kill thin noise.
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    
    # 4. Connected Components Filter (Dust Removal)
    # Remove everything smaller than a bubble fragment.
    # A typical bubble is maybe 20x20 = 400 pixels (roughly).
    # A speck is < 50 pixels.
    # Let's clean anything < 50 pixels.
    
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(thresh, connectivity=8)
    
    min_area = 50 # Heuristic for "Bubble Fragment" size
    
    # Create clean output
    clean_out = np.zeros_like(thresh)
    
    for i in range(1, num_labels): # Skip 0 (background)
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            # Keep this component
            clean_out[labels == i] = 255
            
    return clean_out
