import os
import json
import cv2
import numpy as np
import sys

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from omr.normalization import normalize_perspective
from omr.enhancement import enhance_document_image
from omr.enhancement_copy import enhance_image_copy
from omr.detect_bubbles import detect_all_bubbles
from omr.cluster import cluster_columns, build_rows
from omr.parser import parse_answers_from_clusters
from omr.zone_classifier import classify_zones
from omr.metadata_reader import extract_digits_from_grid_debug
from omr.meta_preprocess import clean_metadata
from omr.answer_preprocess import clean_answers
from omr.smart_parser import parse_smart_grid

# ... (omitted)

def analyze_sheet(image_path, output_dir):
    print(f"Processing: {image_path}")
    base = os.path.basename(image_path)
    
    # 1. Load Image
    img = cv2.imread(image_path)
    if img is None:
        return {"error": "Could not read image"}
        
    debug_base = os.path.join(output_dir, base)
    
    # 2. Universal Normalization
    try:
        norm_img_raw = normalize_perspective(img)
        
        # 2b. Smartphone Enhancement (Flatten/Sharpen)
        norm_img = enhance_document_image(norm_img_raw)
        h, w = norm_img.shape[:2]
        
        # cv2.imwrite(f"{debug_base}_normalized.png", norm_img)
    except Exception as e:
        print(f"Normalization failed: {e}")
        return {"error": "Normalization failed"}
        
    # 3. Zone Classification (Fixed Ratios)
    try:
        zones_coords = classify_zones(norm_img)
        
        # Extract series zone
        sx, sy, sw, sh = zones_coords["series"]
        series_zone = norm_img[sy:sy+sh, sx:sx+sw]
        
        # Extract answer zone
        ax, ay, aw, ah = zones_coords["answers"]
        answers_zone = norm_img[ay:ay+ah, ax:ax+aw]
        
        # Header is just the top part generally, for debug if needed
        # We can reconstruct a "header" from meta + series if strictly needed by downstream
        # but the request implies we just need correct zones. 
        # Let's keep variables consistent if later code uses them.
        
        # For visualization only:
        # header_h = max(int(h*0.25), sy+sh)
        # header = norm_img[0:header_h, :] # approximate header
        
    except Exception as e:
        print(f"Zone detection failed: {e}")
        return {"error": "Zone detection failed"}

    # DEBUG: Visualize Zones
    # cv2.imwrite(f"{debug_base}_zone_header.png", header)
    # cv2.imwrite(f"{debug_base}_zone_answers.png", answers_zone)
    # cv2.imwrite(f"{debug_base}_zone_meta.png", meta_zone) # Deprecated
    # cv2.imwrite(f"{debug_base}_zone_series.png", series_zone)
    
    metadata_result = {}
    answers_result = {}
    bubbles_count = 0
    columns_count = 0
    
    # --- PHASE A: METADATA PIPELINE (Split Roll/Paper) ---
    print("  Scanning Metadata (Structural)...")
    
    # Extract Zones
    mx_r, my_r, mw_r, mh_r = zones_coords["roll_region"]
    roll_zone = norm_img[my_r:my_r+mh_r, mx_r:mx_r+mw_r]
    
    mx_p, my_p, mw_p, mh_p = zones_coords["paper_region"]
    paper_zone = norm_img[my_p:my_p+mh_p, mx_p:mx_p+mw_p]
    try:
        roll_zone = enhance_image_copy(roll_zone)
        paper_zone = enhance_image_copy(paper_zone)
    except Exception as e:
        print(f"Enhancement failed: {e}")
        return {"error": "Enhancement failed"}
    # Save Debug Crops
    # Save Debug Crops
    # cv2.imwrite(f"{debug_base}_zone_roll.png", roll_zone)
    # cv2.imwrite(f"{debug_base}_zone_paper.png", paper_zone)

    # A1. Roll Number (4 Cols)
    if roll_zone.size > 0:
        roll_val = extract_digits_from_grid_debug(
            roll_zone, 
            num_columns=4, 
            grid_rows=10,
            debug_path=f"{debug_base}_zone_roll.png_debug.png"
        )
        metadata_result["roll_number"] = roll_val

    # A2. Paper Code (5 Cols)
    if paper_zone.size > 0:
        paper_val = extract_digits_from_grid_debug(
            paper_zone, 
            num_columns=5, 
            grid_rows=10,
            debug_path=f"{debug_base}_zone_paper.png_debug.png"
        )
        metadata_result["paper_code"] = paper_val

    print(f"  Metadata Found: {metadata_result}")
        
    # --- PHASE B: SERIES PIPELINE ---
    if series_zone.size > 0:
        # Import directly to ensure we get the latest definition
        from omr.metadata_reader import extract_series_from_grid
        
        series_img_path = f"{debug_base}_zone_series.png_debug.png"
        series_enhanced_path = f"{debug_base}_zone_series.png"
        
        series_val = extract_series_from_grid(
            series_zone, 
            num_options=6, # A-F
            debug_path=series_img_path,
            enhanced_path=series_enhanced_path
        )
        metadata_result["series"] = {"value": series_val}
        # print(f"  Series Detected: {series_val}")
        
    # --- PHASE C: ANSWER PIPELINE ---
    if answers_zone.size > 0:
        # Aggressive Cleaning (Ink Focus)
        ans_thresh = clean_answers(answers_zone)
        # cv2.imwrite(f"{debug_base}_ans_thresh.png", ans_thresh)
        
        # Detect Bubbles
        bubbles = detect_all_bubbles(ans_thresh)
        bubbles_count = len(bubbles)
        print(f"  Found {bubbles_count} bubbles in Answer Grid.")
        
        # Infer Topology
        columns = cluster_columns(bubbles)
        columns_count = len(columns)
        print(f"  Clustered into {columns_count} columns.")
        
        # Debug: Check bubbles per column
        for c_idx, col in enumerate(columns):
            print(f"    Column {c_idx+1}: {len(col)} bubbles")
        
        # Parse Answers using Geometry Lock (Printed Grid Lines)
        # We pass 'answers_zone' (the image crop) so the parser can detect lines
        answers_result, grid_cells = parse_smart_grid(ans_thresh, answers_zone)
        
        # Debug Visualization (Draw onto Answer Zone Crop)
        ans_debug = answers_zone.copy()
        
        # Draw the calculated grid cells
        grid_overlay = ans_debug.copy()
        for cell in grid_cells:
            rx, ry, rw, rh = cell["rect"]
            is_marked = cell.get("is_marked", False)
            
            color = (0, 255, 0) if is_marked else (0, 0, 255)
            # Thin line for empty, Thicker for marked
            thickness = 2 if is_marked else 1
            
            cv2.rectangle(grid_overlay, (rx, ry), (rx+rw, ry+rh), color, thickness)
            
        # Blend overlay
        cv2.addWeighted(grid_overlay, 0.5, ans_debug, 0.5, 0, ans_debug)
        
        cv2.imwrite(f"{debug_base}_debug_answers.png", ans_debug)

    return {
        "sheet_id": base,
        "metadata": metadata_result,
        "answers": answers_result,
        "topology_stats": {
            "bubbles_found": bubbles_count,
            "columns_detected": columns_count
        },
        "debug_artifacts": [
            # f"{debug_base}_zone_header.png",
            f"{debug_base}_zone_answers.png",
            f"{debug_base}_debug_meta.png",
            f"{debug_base}_debug_answers.png"
        ]
    }

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    input_dir = os.path.join(base_dir, "input")
    output_dir = os.path.join(base_dir, "output")
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    for f in os.listdir(input_dir):
        f_path = os.path.join(input_dir, f)
        if os.path.isfile(f_path) and f.lower().endswith(('.jpg', '.png', '.jpeg')):
            # Create dedicated output folder for this image
            stem = os.path.splitext(f)[0]
            img_output_dir = os.path.join(output_dir, stem)
            os.makedirs(img_output_dir, exist_ok=True)
            
            # Pass the dedicated folder to analyze_sheet so artifacts go there
            result = analyze_sheet(f_path, img_output_dir)
            
            # Also save the JSON result inside that folder
            out_json = os.path.join(img_output_dir, f"{stem}_smart_result.json")
            with open(out_json, "w") as jf:
                json.dump(result, jf, indent=2)
                
if __name__ == "__main__":
    main()
