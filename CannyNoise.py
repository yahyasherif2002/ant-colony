import cv2
import matplotlib.pyplot as plt
import numpy as np

# Read image
image = cv2.imread("image(3)noise.jfif")

# Convert to grayscale
gray = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)

# --- Salt and Pepper Noise Removal ---
# Median filter is the best choice for salt & pepper noise
# (it replaces each pixel with the median of its neighborhood,
#  effectively removing isolated black/white dots while preserving edges)
denoised = cv2.medianBlur(gray, 3)   # kernel size 3 (must be odd)

# Optional: you can tune the kernel size (3, 5, 7...) — larger = stronger removal
# but may blur fine details. 3 is usually enough for mild salt & pepper noise.

# Apply Gaussian Blur
blurred = cv2.GaussianBlur(
    denoised,
    (5, 5),
    1.4
)

# Apply Canny Edge Detection
edges = cv2.Canny(
    blurred,
    50,
    150
)

# Display results
plt.figure(figsize=(18, 5))

# Original image (convert BGR -> RGB for correct color display in matplotlib)
plt.subplot(1, 4, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

# Grayscale image
plt.subplot(1, 4, 2)
plt.imshow(gray, cmap="gray")
plt.title("Grayscale Image")
plt.axis("off")

# Denoised (median-filtered) image
plt.subplot(1, 4, 3)
plt.imshow(denoised, cmap="gray")
plt.title("After Median Filter (Salt & Pepper Removal)")
plt.axis("off")

# Canny edges
plt.subplot(1, 4, 4)
plt.imshow(edges, cmap="gray")
plt.title("Canny Edges")
plt.axis("off")

plt.tight_layout()
plt.show()
