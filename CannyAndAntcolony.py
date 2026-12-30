import cv2
import numpy as np
import matplotlib.pyplot as plt
import time

# =====================================
# 1. LOAD AND PREPROCESS IMAGE
# =====================================

IMAGE_PATH = "image(3).jfif"  # Change this to your image path

image = cv2.imread(IMAGE_PATH)

if image is None:
    raise FileNotFoundError("Image not found! Check IMAGE_PATH.")

# Resize to make ant simulation faster
image = cv2.resize(image, (256, 256))

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# =====================================
# 2. CANNY EDGE DETECTION
# =====================================

start = time.time()

canny_edges = cv2.Canny(gray, 80, 160)

canny_time = time.time() - start

# =====================================
# 3. CALCULATE IMAGE GRADIENT
# =====================================

gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

gradient = np.sqrt(gx**2 + gy**2)

# Normalize gradient between 0 and 1
gradient = cv2.normalize(
    gradient, None, 0, 1, cv2.NORM_MINMAX
)

# =====================================
# 4. ANT COLONY PARAMETERS
# =====================================

num_ants = 100
iterations = 30
steps = 80

alpha = 1.0
beta = 2.0

evaporation = 0.3
Q = 1.0

height, width = gray.shape

# Initialize pheromone matrix
pheromone = np.ones((height, width), dtype=np.float32) * 0.01

# Eight possible movement directions
directions = [
    (-1, -1), (-1, 0), (-1, 1),
    (0, -1),           (0, 1),
    (1, -1),  (1, 0),  (1, 1)
]

# Choose starting pixels with preference for strong gradients
start_weights = (gradient + 0.01).flatten()
start_weights /= start_weights.sum()

# =====================================
# 5. ANT COLONY SIMULATION
# =====================================

start = time.time()

for iteration in range(iterations):

    for ant in range(num_ants):

        # Select starting position
        start_index = np.random.choice(
            height * width,
            p=start_weights
        )

        y, x = np.unravel_index(
            start_index, (height, width)
        )

        for step in range(steps):

            candidates = []

            # Find valid neighboring pixels
            for dy, dx in directions:

                ny = y + dy
                nx = x + dx

                if 0 <= ny < height and 0 <= nx < width:
                    candidates.append((ny, nx))

            if not candidates:
                break

            # Calculate movement probabilities
            scores = []

            for ny, nx in candidates:

                edge_strength = gradient[ny, nx]
                pheromone_level = pheromone[ny, nx]

                score = (
                    (edge_strength + 0.01) ** alpha *
                    (pheromone_level + 0.01) ** beta
                )

                scores.append(score)

            scores = np.array(scores, dtype=np.float64)
            probabilities = scores / scores.sum()

            # Choose next position
            choice = np.random.choice(
                len(candidates),
                p=probabilities
            )

            y, x = candidates[choice]

            # Deposit pheromone
            pheromone[y, x] += Q * (
                0.2 + gradient[y, x]
            )

    # Evaporation after each iteration
    pheromone *= (1 - evaporation)


aco_time = time.time() - start

# =====================================
# 6. GENERATE ANT EDGE IMAGE
# =====================================

pheromone_normalized = cv2.normalize(
    pheromone, None, 0, 255, cv2.NORM_MINMAX
)

pheromone_normalized = pheromone_normalized.astype(
    np.uint8
)

# Threshold pheromone map
aco_edges = cv2.threshold(
    pheromone_normalized,
    0,
    255,
    cv2.THRESH_BINARY + cv2.THRESH_OTSU
)[1]

# =====================================
# 7. DISPLAY RESULTS
# =====================================

plt.figure(figsize=(12, 8))

plt.subplot(2, 2, 1)
plt.imshow(gray, cmap='gray')
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(canny_edges, cmap='gray')
plt.title("Canny Edge Detection")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(pheromone_normalized, cmap='hot')
plt.title("Ant Pheromone Map")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(aco_edges, cmap='gray')
plt.title("Ant Colony Edge Detection")
plt.axis("off")

plt.tight_layout()
plt.show()

# =====================================
# 8. COMPARISON
# =====================================

print("========== RESULTS ==========")

print(f"Canny execution time: {canny_time:.4f} seconds")
print(f"ACO execution time:   {aco_time:.4f} seconds")

print(
    "Canny edge pixels:",
    np.count_nonzero(canny_edges)
)

print(
    "ACO edge pixels:",
    np.count_nonzero(aco_edges)
)
