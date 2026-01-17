from .bubbles import is_filled
from .cluster import build_rows
import cv2

def parse_answers_from_clusters(thresh, columns):
    """
    Parses answers from learned columns/rows topology.
    - columns: List of bubble lists, each representing a vertical block.
    """
    q = 1
    answers = {}
    
    # We iterate through each detected column block (e.g., Q1-25, Q26-50...)
    for col_idx, col in enumerate(columns):
        # Build rows for this column
        rows = build_rows(col)
        
        for row_idx, row in enumerate(rows):
            # Row contains a list of bubble tuples (x,y,w,h)
            # Typically 4 or 5 options (a,b,c,d,e).
            
            # Relative Voting Logic
            fill_ratios = []
            valid_bubbles = []
            
            for i, (x, y, w, h) in enumerate(row):
                # Shrink ROI to exclude border (dark pixels of the circle itself)
                # Typically 2-3 pixels is enough
                pad = 4
                if w > 2*pad and h > 2*pad:
                    roi = thresh[y+pad:y+h-pad, x+pad:x+w-pad]
                else:
                    roi = thresh[y:y+h, x:x+w]
                    
                total = roi.size
                if total == 0:
                    fill_ratios.append(0)
                else:
                    filled = cv2.countNonZero(roi)
                    fill_ratios.append(filled / total)
                
            # Decisions based on comparison
            # 1. Find max fill
            if not fill_ratios: continue
            
            max_fill = max(fill_ratios)
            max_idx = fill_ratios.index(max_fill)
            
            # 2. Thresholds
            # ABS_THRESH: Min fill to be considered marked at all (e.g. 0.45)
            # REL_MARGIN: How much higher it must be than the average of others
            
            ABS_THRESH = 0.40
            
            # Check if likely empty
            if max_fill < ABS_THRESH:
                answers[str(q)] = {"value": None, "error": "empty"}
                q += 1
                continue
                
            # Check for multiple marks (valid competition)
            # If any other bubble is within 20% of the max_fill, it's ambiguous
            sorted_fills = sorted(fill_ratios, reverse=True)
            if len(sorted_fills) > 1:
                second_best = sorted_fills[1]
                if second_best > (max_fill * 0.85):
                     answers[str(q)] = {"value": None, "error": "multiple_marks"}
                     q += 1
                     continue
            
            # Winner Found
            answers[str(q)] = chr(ord('a') + max_idx)
            q += 1
            
    return answers
