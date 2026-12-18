import numpy as np
import cv2
img = cv2.imread("/home/zhangqj/Documents/space_robot_group_work/space-robot/second_frame.jpg")
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# 1. Find red face to get the ROI
red_mask = cv2.inRange(hsv, (0, 120, 70), (12, 255, 255)) | \
           cv2.inRange(hsv, (168, 120, 70), (180, 255, 255))

ys, xs = np.where(red_mask > 0)
x0, x1 = max(xs.min() - 15, 0), min(xs.max() + 15, img.shape[1])
y0, y1 = max(ys.min() - 15, 0), min(ys.max() + 15, img.shape[0])

# 2. Canny inside the small ROI around the triangle
roi_gray = gray[y0:y1, x0:x1]
edges = cv2.Canny(roi_gray, 50, 150)

# 3. Combine red mask + Canny edges (dilate edges slightly to close gaps)
roi_red = red_mask[y0:y1, x0:x1]
combined = cv2.bitwise_or(roi_red, cv2.dilate(edges, np.ones((3,3), np.uint8)))

# 4. Get outer contour of the 3D wedge
cnts, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
cnt = max(cnts, key=cv2.contourArea)

# 5. Approximate to 4-5 vertices (front 3 + back thickness corners)
approx = cv2.approxPolyDP(cnt, 0.03 * cv2.arcLength(cnt, True), True)
pts_2d = approx.reshape(-1, 2).astype(np.float32) + np.array([x0, y0])

print(f"Detected {len(pts_2d)} points:", pts_2d)