import cv2
import numpy as np
import os

def create_placeholders():
    css_dir = "e:/final year project/app/frontend/css"
    os.makedirs(css_dir, exist_ok=True)
    
    # 1. Create a 224x224 tech scan grid for the spatial branch placeholder
    spatial = np.zeros((224, 224, 3), dtype=np.uint8)
    # Draw tech gridlines
    for i in range(0, 224, 16):
        cv2.line(spatial, (i, 0), (i, 224), (20, 30, 50), 1)
        cv2.line(spatial, (0, i), (224, i), (20, 30, 50), 1)
    # Draw crosshairs
    cv2.drawMarker(spatial, (112, 112), (0, 242, 254), cv2.MARKER_CROSS, 30, 1)
    cv2.circle(spatial, (112, 112), 40, (0, 242, 254), 1, cv2.LINE_AA)
    # Add text
    cv2.putText(spatial, "SPATIAL BRANCH STANDBY", (15, 205), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (90, 110, 140), 1, cv2.LINE_AA)
    
    cv2.imwrite(os.path.join(css_dir, "placeholder_crop.jpg"), spatial)
    print("Created placeholder_crop.jpg")
    
    # 2. Create an 88x88 spectrogram grid for the frequency branch placeholder
    freq = np.zeros((88, 88, 3), dtype=np.uint8)
    # Draw circular wave patterns
    for r in range(10, 80, 15):
        cv2.circle(freq, (44, 44), r, (142, 45, 226), 1, cv2.LINE_AA)
    # Draw diagonal crosslines
    cv2.line(freq, (0, 0), (88, 88), (30, 20, 50), 1)
    cv2.line(freq, (88, 0), (0, 88), (30, 20, 50), 1)
    # Add text
    cv2.putText(freq, "DCT SPECTRA", (8, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.25, (90, 110, 140), 1, cv2.LINE_AA)
    
    cv2.imwrite(os.path.join(css_dir, "placeholder_dct.jpg"), freq)
    print("Created placeholder_dct.jpg")

if __name__ == "__main__":
    create_placeholders()
