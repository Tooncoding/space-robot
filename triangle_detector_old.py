import cv2
import numpy as np
image = cv2.imread("/home/zhangqj/Documents/space_robot_group_work/space-robot/second_frame.jpg")
def goal_detector(image):

    hsv = cv2.cvtColor(image,cv2.COLOR_BGR2HSV)
    # 2. Red wraps at 0/180 — use two ranges
    # Range 1: Catches reds near 0° (picker 0° - 20°)
    lower_red1 = np.array([0, 100, 50])
    upper_red1 = np.array([12, 255, 255])

    # Range 2: Catches reds near 360° (picker 340° - 359°) -> OpenCV 170-180
    lower_red2 = np.array([175, 100, 50])
    upper_red2 = np.array([178, 255, 255])

    # Combine them: "Is the pixel in Range 1 OR Range 2?"
    mask1 = cv2.inRange(hsv, lower_red1, upper_red1)
    mask2 = cv2.inRange(hsv, lower_red2, upper_red2)
    mask = mask1 | mask2

    # 3. Clean up: remove speckles and fill holes
    kernel = np.ones((3,3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    # 4. Find contours, keep the largest (only red object in frame)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        raise RuntimeError("No red object found")

    triangle = max(contours, key=cv2.contourArea)

    # 5. Approximate to 3 vertices
    peri = cv2.arcLength(triangle, True)
    approx = cv2.approxPolyDP(triangle, 0.02 * peri, True)
    print(f" approx is {approx}")
    if len(approx) == 3:
        pts = approx.reshape(3, 2)
        print("Triangle vertices:", pts)

    fovy_deg = 30 #hardcoded

    # 2. Define your render resolution (must match what you pass to Renderer)
    img_width = 640
    img_height = 480

    # 3. Calculate focal length in pixels
    f = (img_height / 2.0) / np.tan(np.deg2rad(fovy_deg) / 2.0)

    # 4. Construct the intrinsic matrix K
    # Assuming the principal point is exactly in the center
    cx = img_width / 2.0
    cy = img_height / 2.0
    K = np.array([[f, 0, cx],
                [0, f, cy],
                [0,  0,  1]], dtype=np.float32)
    dist_coeffs = np.zeros(5) # No distortion in MuJoCo

    alpha = 0
    beta= -1.57
    gamma = 0

    o_vertice1 = np.array([0, 0 ,0.1]) 
    o_vertice2 = np.array([0, 0.1 ,0.1]) 
    o_vertice3 = np.array([0.0968, 0.05, 0.1])
    o_vertice4 = np.array([0.0968, 0.05, 0])

    rot_x = np.array([[1,0,0],[0,np.cos(alpha),-np.sin(alpha)],[0,np.sin(alpha),np.cos(alpha)]])
    rot_y = np.array([[np.cos(beta),0,np.sin(beta)],[0,1,0],[-np.sin(beta),0,np.cos(beta)]])
    rot_z = np.array([[np.cos(gamma),-np.sin(gamma),0],[np.sin(gamma),np.cos(gamma),0],[0,0,1]])
    vertice1 = o_vertice1  @ rot_x @ rot_y @ rot_z
    vertice2 = o_vertice2  @ rot_x @ rot_y @ rot_z
    vertice3 = o_vertice3  @ rot_x @ rot_y @ rot_z
    vertice4 = o_vertice4  @ rot_x @ rot_y @ rot_z
    pts_3d_after = np.array([vertice1,vertice2,vertice3,vertice4])
    print(f"pts_3d_after is {pts_3d_after}")
    pts_2d = np.array([[315,226],[345,226],[330,196],[337,192]])

    pts_3d_after = np.ascontiguousarray(pts_3d_after, dtype=np.float32).reshape(-1, 3)
    pts_2d = np.ascontiguousarray(pts_2d, dtype=np.float32).reshape(-1, 2)

    # Use RANSAC to ignore the 3 edge points!
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        pts_3d_after, 
        pts_2d, 
        K, 
        dist_coeffs,
        iterationsCount=100,
        reprojectionError=5.0, # Max pixels of error allowed
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if success:
        print("Found pose!")
        print("Number of true corners (inliers):", len(inliers))
        print("Indices of true corners:", inliers.flatten())
        print("Rvec is",rvec)
        print("Tvec is",tvec)
    else:
        print("RANSAC failed.")
    return rvec,tvec
goal_detector(image)