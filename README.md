# Ant Colony Edge Detection

An interactive Python project that explores how an artificial ant colony can detect and trace image edges. The project combines ant movement and pheromone deposition with edge detection using OpenCV's Canny algorithm.

## Project Overview

The simulation places artificial ants on an image and allows them to move across it while depositing pheromones when they encounter detected edge pixels. The pheromone map can then be compared with the Canny edge map to evaluate how closely the ant colony follows the image edges.

## Main Features

- Image-based ant colony simulation.
- Canny edge detection using OpenCV.
- Pheromone deposition on detected edge pixels.
- Continuous forward movement with left and right turns of 45 degrees.
- Configurable ant population and simulation settings.
- Multiple background image choices.
- Visual comparison between the ant-generated result and the Canny edge reference.
- A completion graph comparing the simulation with a standard/reference curve.
- Calculation of the difference (gap) between the actual and reference completion curves.

## How It Works

1. An input image is loaded and prepared for processing.
2. The image is converted to grayscale and processed with Canny edge detection.
3. Artificial ants move through the image.
4. When ants encounter edge pixels, they deposit pheromones.
5. The pheromone map represents the paths explored by the colony.
6. The simulation's edge coverage is measured and compared with the reference completion curve.

The comparison is based on the difference between the actual simulation curve and the reference curve. The reference is a benchmark for evaluating the simulation, not a guarantee that every run will achieve the same result.

## Requirements

The project uses Python and the following libraries:

- Python 3
- OpenCV (opencv-python)
- NumPy
- Pygame
- Matplotlib

Install the required libraries with:

```bash
python -m pip install opencv-python numpy pygame matplotlib
```

## Running the Project

1. Clone or download this repository.
2. Make sure the required Python libraries are installed.
3. Keep the input images in the locations expected by the simulation.
4. Open the project folder and run the main simulation Python file.

The main script name and image paths depend on the version of the project you are running.

## Project Goal

The goal is to explore whether ant-colony behaviour and pheromone trails can be used to identify image edges, and to evaluate the resulting coverage against a Canny edge-detection reference.

## License

No license has been specified for this repository. Unless a license is added, all rights are reserved by the repository owner.