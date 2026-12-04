
# WORKSHOP 2 – Object Detection Using Web Camera
## NAME : UDHAYA S
## REG NO : 212225230287

## Aim

To access the **laptop camera**, capture an image, and detect objects using **YOLOv8**.

## Requirements

- Anaconda
- Jupyter Notebook
- Laptop Camera

## Steps

1. Open **Jupyter Notebook** using Anaconda.
2. Access your **laptop camera** using OpenCV.
3. Wait for **5 seconds** and capture an image.
4. Display the captured image.
5. Apply **YOLOv8 object detection**.
6. Display the detected image with **bounding boxes and labels**.

## Algorithm

```text
Laptop Camera
      ↓
Capture Image
      ↓
Display Image
      ↓
YOLOv8 Detection
      ↓
Display Detected Objects
```
### PROGRAM:
~~~ python
%pip install ultralytics
model = YOLO("yolov8m.pt")
print("YOLOv8 model loaded successfully!")
from ultralytics import YOLO
import cv2
import matplotlib.pyplot as plt
import time

# Load YOLOv8 model
model = YOLO("yolov8m.pt")

# Open laptop camera
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
else:
    print("Camera opened. Capturing image in 5 seconds...")
    time.sleep(5)

    # Capture image
    ret, frame = cap.read()

    if ret:
        # Save original captured image
        cv2.imwrite("captured_image.jpg", frame)

        # Display original image
        plt.figure(figsize=(8, 6))
        plt.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        plt.title("Captured Image")
        plt.axis("off")
        plt.show()

        # Perform YOLOv8 object detection
        results = model(frame, conf=0.60, verbose=False)

        # Draw bounding boxes and labels
        detected_image = results[0].plot()

        # Save detected image
        cv2.imwrite("yolov8_output.jpg", detected_image)

        # Display detected image
        plt.figure(figsize=(8, 6))
        plt.imshow(cv2.cvtColor(detected_image, cv2.COLOR_BGR2RGB))
        plt.title("YOLOv8 Object Detection")
        plt.axis("off")
        plt.show()

    else:
        print("Error: Failed to capture image.")

# Release camera
cap.release()
cv2.destroyAllWindows()
~~~
 ### output
 
 <img width="932" height="751" alt="image" src="https://github.com/user-attachments/assets/72a85bf7-ac99-401f-9b07-3ea2db36ebf2" />




## GitHub Reference

[https://github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)

**Platform:** Anaconda + Jupyter Notebook only.
