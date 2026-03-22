import streamlit as st
import cv2
import numpy as np

st.title("Image Noise Removal with Multiple Filters")

uploaded_file = st.file_uploader("Upload an image", type=["jpg","png","jpeg"])

if uploaded_file is not None:
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    image = cv2.imdecode(file_bytes, 1)

    st.subheader("Original Image")
    st.image(image, channels="BGR")

    filters_selected = st.multiselect(
        "Select Filters to Apply (Order Matters)",
        [
            "Gaussian Blur",
            "Median Filter",
            "Bilateral Filter",
            "Average Blur",
            "Sharpen",
            "Edge Detection",
            "Emboss",
            "Grayscale",
            "Threshold",
            "Canny Edge"
        ]
    )

    # Apply selected filters in order
    filtered = image.copy()
    for f in filters_selected:
        if f == "Gaussian Blur":
            filtered = cv2.GaussianBlur(filtered,(7,7),0)
        elif f == "Median Filter":
            filtered = cv2.medianBlur(filtered,3)
        elif f == "Bilateral Filter":
            filtered = cv2.bilateralFilter(filtered,9,50,50)
        elif f == "Average Blur":
            filtered = cv2.blur(filtered,(3,3))
        elif f == "Sharpen":
            kernel = np.array([[0,-1,0], [-1,5,-1], [0,-1,0]])
            filtered = cv2.filter2D(filtered,-1,kernel)
        elif f == "Edge Detection":
            kernel = np.array([[-1,-1,-1], [-1,8,-1], [-1,-1,-1]])
            filtered = cv2.filter2D(filtered,-1,kernel)
        elif f == "Emboss":
            kernel = np.array([[-2,-1,0], [-1,1,1], [0,1,2]])
            filtered = cv2.filter2D(filtered,-1,kernel)
        elif f == "Grayscale":
            filtered = cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)
        elif f == "Threshold":
            gray = cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)
            _, filtered = cv2.threshold(gray,127,255,cv2.THRESH_BINARY)
        elif f == "Canny Edge":
            gray = cv2.cvtColor(filtered, cv2.COLOR_BGR2GRAY)
            filtered = cv2.Canny(gray,100,200)

    st.subheader("Filtered Image")
    if len(filtered.shape) == 2:
        st.image(filtered)
    else:
        st.image(filtered, channels="BGR")