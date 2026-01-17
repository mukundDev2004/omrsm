try:
    from paddleocr import PaddleOCR
    PADDLE_AVAILABLE = True
except ImportError:
    PADDLE_AVAILABLE = False
    print("Warning: paddleocr not found. OCR features will be disabled.")

class OCRProcessor:
    def __init__(self, lang='en'):
        if PADDLE_AVAILABLE:
            # Initialize PaddleOCR
            self.ocr = PaddleOCR(use_angle_cls=True, lang=lang)
        else:
            self.ocr = None

    def extract_text(self, image):
        if not self.ocr:
            return ""
        
        result = self.ocr.ocr(image)
        if not result or result[0] is None:
            return ""
            
        # Extract text from result list
        text_lines = [line[1][0] for line in result[0]]
        return " ".join(text_lines)
