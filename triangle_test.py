import cv2
import numpy as np
THRESH_MODE = cv2.THRESH_BINARY_INV  # Inverse binary
THRESH_VAL = 93                      # Threshold value
BLUR_KERNEL = (1, 1)                 # Blur kernel
MIN_AREA = 400                       # Minimum area
APPROX_ACC = 0.045      
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

if BLUR_KERNEL != (1, 1):
    gray = cv2.GaussianBlur(gray, BLUR_KERNEL, 0)

_, mask = cv2.threshold(gray, THRESH_VAL, 255, THRESH_MODE)
contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

out = img.copy()
detected = []

for cnt in contours:
    area = cv2.contourArea(cnt)
    if area < MIN_AREA:
        continue

    approx = cv2.approxPolyDP(cnt, APPROX_ACC * cv2.arcLength(cnt, True), True)
    print(approx)
    x, y, w, h = cv2.boundingRect(approx)
    M = cv2.moments(approx)

    cx, cy = (int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])) if M["m00"] else (x + w // 2, y + h // 2)
    print(cx,cy)
    if len(approx) == 3:
        pnp_points = np.insert(approx,-1,[cx,cy])