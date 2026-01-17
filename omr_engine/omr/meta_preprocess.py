import cv2

def clean_metadata(img):
    g=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    g=cv2.equalizeHist(g)
    g=cv2.GaussianBlur(g,(5,5),0)
    return cv2.adaptiveThreshold(g,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY_INV,11,2)
