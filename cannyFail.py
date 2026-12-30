import cv2
import matplotlib.pyplot as plt

# Read image
image = cv2.imread("image(3)noise.jfif")

# Convert to grayscale
gray = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2GRAY
)

# Apply Gaussian Blur
blurred = cv2.GaussianBlur(
    gray,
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
plt.figure(figsize=(15, 5))

# Original image (convert BGR -> RGB for correct color display in matplotlib)
plt.subplot(1, 3, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Image")
plt.axis("off")

# Grayscale image
plt.subplot(1, 3, 2)
plt.imshow(gray, cmap="gray")
plt.title("Grayscale Image")
plt.axis("off")

# Canny edges
plt.subplot(1, 3, 3)
plt.imshow(edges, cmap="gray")
plt.title("Canny Edges")
plt.axis("off")

plt.tight_layout()
plt.show()
