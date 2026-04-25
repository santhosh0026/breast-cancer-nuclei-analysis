import cv2
import numpy as np
import matplotlib.pyplot as plt
import sys

if len(sys.argv) < 2:
    print("Usage: python main_simple.py image.jpg")
    sys.exit()

image_path = sys.argv[1]

# Load image
img = cv2.imread(image_path)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

print("✓ Image loaded")

# Step 1: Blur
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
print("✓ Blur applied")

# Step 2: Threshold
_, binary = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)
print("✓ Threshold applied")

# Step 3: Find nuclei
contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
print(f"✓ Found {len(contours)} nuclei")

# Step 4: Count
normal = 0
suspicious = 0

for contour in contours:
    area = cv2.contourArea(contour)
    if area > 200:
        suspicious += 1
    else:
        normal += 1

# Step 5: Results
print("\n" + "="*40)
print("ANALYSIS RESULTS:")
print("="*40)
print(f"Total Nuclei: {len(contours)}")
print(f"Normal: {normal}")
print(f"Suspicious: {suspicious}")

pct = (suspicious / len(contours) * 100) if len(contours) > 0 else 0
print(f"Suspicious: {pct:.1f}%")

if pct > 30:
    print("\n⚠️  CLASSIFICATION: SUSPICIOUS")
else:
    print("\n✓ CLASSIFICATION: NORMAL")
print("="*40)

# Draw and show
result = img.copy()
cv2.drawContours(result, contours, -1, (0, 255, 0), 2)

# Display
plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
plt.title('Original')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(binary, cmap='gray')
plt.title('Binary')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
plt.title('Detected Nuclei')
plt.axis('off')

plt.tight_layout()
plt.show()