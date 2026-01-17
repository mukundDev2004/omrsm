import numpy as np
from sklearn.cluster import DBSCAN

def cluster_columns(bubbles):
    """
    Groups bubbles into vertical columns using DBSCAN on X-coordinates.
    Returns list of lists (columns).
    """
    if not bubbles:
        return []
        
    X = np.array([[b[0]] for b in bubbles])
    
    # eps=75 covers the gap between column items vs gap between columns
    # In 2000px width, columns might be 150-200px apart.
    # Sub-columns (A,B,C,D) pitch is likely ~55-60px.
    # eps=55 shattered Scanner. eps=65 merged Mobile.
    # Trying 60.
    db = DBSCAN(eps=60, min_samples=5).fit(X)
    
    columns = {}
    for bubble, label in zip(bubbles, db.labels_):
        if label == -1: continue # Noise
        columns.setdefault(label, []).append(bubble)
        
    # Sort columns left-to-right
    sorted_cols = sorted(columns.values(), key=lambda c: np.mean([b[0] for b in c]))
    return sorted_cols

def build_rows(column):
    """
    Buckets bubbles within a single column into rows using DBSCAN on Y-coordinates.
    """
    if not column: return []
    
    # Cluster Y-coordinates
    Y = np.array([[b[1]] for b in column])
    
    # Eps: Max vertical distance to be in same row
    # Typical bubble height ~40-50px. Center-to-center variance in a row is small.
    # Row gap is ~60px.
    # So eps=25 should group "same row" but separate "next row".
    db = DBSCAN(eps=25, min_samples=1).fit(Y)
    
    rows = {}
    for bubble, label in zip(column, db.labels_):
        rows.setdefault(label, []).append(bubble)
        
    # Sort rows by Y (using average Y of the row)
    sorted_rows = sorted(rows.values(), key=lambda r: np.mean([b[1] for b in r]))
    
    # Sort bubbles inside each row by X (left to right)
    final_rows = [sorted(r, key=lambda b: b[0]) for r in sorted_rows]
    
    return final_rows
