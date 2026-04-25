import streamlit as st
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

st.set_page_config(page_title="Breast Cancer Analysis", page_icon="🔬")

st.title("🔬 Breast Cancer Nuclei Analysis")
st.write("Upload a microscopic image to analyze cell nuclei")

# Upload image
uploaded_file = st.file_uploader("Choose image (JPG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Load image
    image = Image.open(uploaded_file)
    image_array = np.array(image)
    
    # Convert to grayscale if color
    if len(image_array.shape) == 3:
        gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    else:
        gray = image_array
    
    st.subheader("Original Image")
    st.image(image, use_column_width=True)
    
    # Run analysis when button clicked
    if st.button("📊 Analyze Image"):
        with st.spinner("Analyzing..."):
            
            # Step 1: Blur
            blurred = cv2.GaussianBlur(gray, (5, 5), 0)
            
            # Step 2: Threshold
            _, binary = cv2.threshold(blurred, 127, 255, cv2.THRESH_BINARY)
            
            # Step 3: Find nuclei
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            # Step 4: Count
            normal = 0
            suspicious = 0
            
            for contour in contours:
                area = cv2.contourArea(contour)
                if area > 200:
                    suspicious += 1
                else:
                    normal += 1
            
            # Step 5: Draw results
            result_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            cv2.drawContours(result_img, contours, -1, (0, 255, 0), 2)
            
            # Display results
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Nuclei", len(contours))
            with col2:
                st.metric("Normal", normal)
            with col3:
                st.metric("Suspicious", suspicious)
            
            # Show images
            st.subheader("Analysis Results")
            col1, col2 = st.columns(2)
            
            with col1:
                st.image(binary, caption="Binary Image", use_column_width=True)
            
            with col2:
                st.image(cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB), 
                        caption="Detected Nuclei", use_column_width=True)
            
            # Final result
            st.markdown("---")
            suspicious_pct = (suspicious / len(contours) * 100) if len(contours) > 0 else 0
            
            if suspicious_pct > 30:
                st.error(f"⚠️ SUSPICIOUS ({suspicious_pct:.1f}% abnormal) - Consult doctor")
            else:
                st.success(f"✓ NORMAL ({suspicious_pct:.1f}% abnormal)")