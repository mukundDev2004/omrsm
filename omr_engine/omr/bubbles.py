import cv2

def is_filled(bubble_img, threshold=0.45):
    """
    Determines if a bubble is filled based on non-zero pixel ratio.
    """
    total = bubble_img.size
    filled = cv2.countNonZero(bubble_img)
    return (filled / total) > threshold
