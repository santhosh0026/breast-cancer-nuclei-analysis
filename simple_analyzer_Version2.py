import cv2
import numpy as np
import matplotlib.pyplot as plt

class SimplNucleiAnalyzer:
    """Simple Breast Cancer Nuclei Analyzer"""
    
    def __init__(self, image_path):
        """Load image"""
        self.img = cv2.imread(image_path)
        self.gray = cv2.cvtColor(self.img, cv2.COLOR_BGR2GRAY)
        print("✓ Image loaded")
    
    def analyze(self):
        """Run simple analysis"""
        
        # Step 1: Blur image (remove noise)
        blurred = cv2.GaussianBlur(self.gray, (5, 5), 0)
        print("✓ Image blurred")
        
        # Step 2: Create black & white image
        _, binary = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)
        print("✓ Thresholding done")
        
        # Step 3: Find nuclei (circles/blobs)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        print(f"✓ Found {len(contours)} nuclei")
        
        # Step 4: Count suspicious nuclei
        normal_count = 0
        suspicious_count = 0
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            # If nuclei is large = suspicious
            if area > 200:
                suspicious_count += 1
            else:
                normal_count += 1
        
        # Step 5: Display results
        result_img = self.img.copy()
        cv2.drawContours(result_img, contours, -1, (0, 255, 0), 2)
        
        print("\n" + "="*40)
        print("RESULTS:")
        print("="*40)
        print(f"Total Nuclei: {len(contours)}")
        print(f"Normal: {normal_count}")
        print(f"Suspicious: {suspicious_count}")
        
        # Final diagnosis
        if suspicious_count > len(contours) * 0.3:
            print("\n⚠️  SUSPICIOUS - Recommend doctor visit")
        else:
            print("\n✓ NORMAL - No major issues")
        print("="*40)
        
        # Show images
        self.show_results(self.gray, binary, result_img)
    
    def show_results(self, gray, binary, result):
        """Display results"""
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 3, 1)
        plt.imshow(gray, cmap='gray')
        plt.title('Original')
        plt.axis('off')
        
        plt.subplot(1, 3, 2)
        plt.imshow(binary, cmap='gray')
        plt.title('Binary Image')
        plt.axis('off')
        
        plt.subplot(1, 3, 3)
        plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
        plt.title('Detected Nuclei')
        plt.axis('off')
        
        plt.tight_layout()
        plt.show()