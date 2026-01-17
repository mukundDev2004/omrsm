def classify_zones(norm):
    h,w = norm.shape[:2]

    # Adjusted Ratios based on user feedback
    # Header is roughly top 30% of the page
    # "Roll No" = Left Half of Header
    # "Paper Code" = Right Half of Header
    # "Series" = Center (Optionally, but mainly covered by Paper/Roll split or specific crop)
    
    zones = {
        # Roll Number: Left Half (0% to 50% width), Top ~25% height
        "roll_region": (int(w*0.021), int(h*0.068), int(w*0.12), int(h*0.187)),
        
        # Paper Code: Right Half (50% to 100% width), Top ~25% height
        "paper_region": (int(w*0.212), int(h*0.068), int(w*0.148), int(h*0.187)),
        
        # Series: Top-Center (Strict crop if needed specifically)
        # Keeping it for backward compatibility or specific checks, 
        # but Roll/Paper are primary now.
        "series":   (int(w*0.42), int(h*0.13), int(w*0.11), int(h*0.08)), 
        
        # Answers: Middle (Same as before, roughly)
        "answers":  (0, int(h*0.28), w, int(h*0.53)) # y_end ~ 92%
    }
    return zones
