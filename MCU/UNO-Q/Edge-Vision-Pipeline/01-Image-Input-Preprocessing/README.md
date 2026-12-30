# Task 1: Image Input & OpenCV Preprocessing (UNO Q)

Part of the **UNO Q Edge Vision Pipeline** project for ARISE and the UNR Edge Intelligence REU.

## What This Does
Loads local test images (`sample_images/`) on the Arduino UNO Q's Linux environment and preprocesses each image into a model-ready tensor:
- Resizes to `(224, 224)` (`width x height`)
- Converts color channels from `BGR` (OpenCV default) to `RGB`
- Scales pixels to `float32` and normalizes with `mean=(0.485, 0.456, 0.406)` and `std=(0.229, 0.224, 0.225)`
- Transposes layout from `HWC` to `CHW` and adds a batch dimension -> `(1, 3, 224, 224)`

## Folder Contents
- `main.py` — Image loading and preprocessing script (with a commented camera loop hook for future live capture)
- `sample_images/` — Sample test images across different resolutions and orientations (`dog.jpg`, `landscape.jpg`, `mug.jpg`, `night_street.jpg`, `plant.jpg`)
- `README.md` — This summary

## How to Run
Run `main.py` inside your Arduino App Lab project (or via Python on the UNO Q Linux side) with `sample_images/` in the expected path.

## Sample Output
```text
dog.jpg | raw=(360, 535, 3) (uint8) -> tensor=(1, 3, 224, 224) (float32) | min=-2.1008, max=2.6226
landscape.jpg | raw=(3375, 6000, 3) (uint8) -> tensor=(1, 3, 224, 224) (float32) | min=-2.0837, max=2.2489
mug.jpg | raw=(350, 627, 3) (uint8) -> tensor=(1, 3, 224, 224) (float32) | min=-2.1179, max=2.6400
night_street.jpg | raw=(2667, 4000, 3) (uint8) -> tensor=(1, 3, 224, 224) (float32) | min=-2.1179, max=2.5703
plant.jpg | raw=(5106, 3404, 3) (uint8) -> tensor=(1, 3, 224, 224) (float32) | min=-2.0665, max=2.4831
