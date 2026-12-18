import cv2
import numpy as np
import math
# Parameters from the UI
             # Approximation accuracy (4.5%)
img = cv2.imread("/home/zhangqj/Documents/space_robot_group_work/space-robot/first_frame.jpg")
def black_pixel(x,y):    
    pixel = img[y, x].reshape(1, 1, 3)
    rgb = cv2.cvtColor(pixel, cv2.COLOR_BGR2RGB)
    print(f"rgb is {rgb}")
    lower_black = (0, 0, 0)
    upper_black = (180, 255, 60) 
    lower = np.array(lower_black)
    upper = np.array(upper_black)
    return bool(np.all(rgb >= lower) and np.all(rgb <= upper))
def cal_distance(pix1,pix2):
    return math.sqrt(((pix1[0]-pix2[0])**2)+((pix1[1]-pix2[1])**2))
def goal_detector(img):

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Red front face mask
    red_mask = cv2.inRange(hsv, (0, 120, 70), (12, 255, 255)) | \
            cv2.inRange(hsv, (168, 120, 70), (180, 255, 255))

    # Dark black thickness mask (only near the red triangle to avoid background)
    black_mask = cv2.inRange(gray, 0, 55)

    # Combine and dilate slightly to merge red + black side into one blob
    tri_mask = cv2.bitwise_or(red_mask, black_mask)
    kernel = np.ones((5, 5), np.uint8)
    tri_mask = cv2.morphologyEx(tri_mask, cv2.MORPH_CLOSE, kernel)

   
    ys, xs = np.where(red_mask > 0)
    if len(xs) == 0:
        raise RuntimeError("No red triangle found")

    x0, x1 = max(xs.min() - 15, 0), min(xs.max() + 15, img.shape[1])
    y0, y1 = max(ys.min() - 15, 0), min(ys.max() + 15, img.shape[0])

    roi_mask = np.zeros_like(tri_mask)
    roi_mask[y0:y1, x0:x1] = tri_mask[y0:y1, x0:x1]

    contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(contours, key=cv2.contourArea)

    # Approximate outer perimeter of the 3D wedge
    approx = cv2.approxPolyDP(cnt, 0.03 * cv2.arcLength(cnt, True), True)
    pts_2d = approx.reshape(-1, 2).astype(np.float32)
    black_list = []
    red_list = []
    for pt in pts_2d:
        print(pt[0],pt[1])
        if black_pixel(int(pt[0]),int(pt[1])) == True:
            black_list.append([int(pt[0]),int(pt[1])])
        else:
            red_list.append([int(pt[0]),int(pt[1])])
    print(black_list)
    print(red_list)   
    total_dis = []
    for black in black_list:
        for red in red_list:
            total_dis.append(cal_distance(black,red))
    closest_pix_idx = total_dis.index(min(total_dis))
    print(f"the closest pix is {closest_pix_idx}")
         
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
    o_vertice_list = [np.array([0, 0.1, 0]),np.array([0, 0, 0.1]),np.array([0.0968, 0.05, 0]),np.array([0.0968, 0.05, 0.1])]
    #if look at "fisrt_frame.jpg", the first element is top black point , the second is the top red point to the left, the third point is the black pixel at the top then the top red, last element is centroid 


    rot_x = np.array([[1,0,0],[0,np.cos(alpha),-np.sin(alpha)],[0,np.sin(alpha),np.cos(alpha)]])
    rot_y = np.array([[np.cos(beta),0,np.sin(beta)],[0,1,0],[-np.sin(beta),0,np.cos(beta)]])
    rot_z = np.array([[np.cos(gamma),-np.sin(gamma),0],[np.sin(gamma),np.cos(gamma),0],[0,0,1]])

    if closest_pix_idx in [0,1]:
        pts_2d[0] = black_list[0]
        o_vertice1 = o_vertice_list[2]
        if closest_pix_idx == 0:
            pts_2d[1] = red_list[0]
            pts_2d[2] = black_list[1]
            pts_2d[3] = red_list[1]
            o_vertice2 = o_vertice_list[3]
            o_vertice3 = o_vertice_list[1]
            o_vertice4 = o_vertice_list[0]
        else:
            pts_2d[1] = red_list[1]
            pts_2d[2] = black_list[1]
            pts_2d[3] = red_list[0]
            o_vertice2 = o_vertice_list[3]
            o_vertice3 = o_vertice_list[1]
            o_vertice4 = o_vertice_list[0]

    else:
        pts_2d[0] = black_list[1]
        o_vertice1 = o_vertice_list[2]
        if closest_pix_idx == 2:
            pts_2d[1] = red_list[0]
            pts_2d[2] = black_list[0]
            pts_2d[3] = red_list[1]
            o_vertice2 = o_vertice_list[3]
            o_vertice3 = o_vertice_list[1]
            o_vertice4 = o_vertice_list[0]
        else:
            pts_2d[1] = red_list[1]
            pts_2d[2] = black_list[0]
            pts_2d[3] = red_list[0]
            o_vertice2 = o_vertice_list[3]
            o_vertice3 = o_vertice_list[1]
            o_vertice4 = o_vertice_list[0]

    print(f"pts 2d is {pts_2d}")
    print(o_vertice1,o_vertice2,o_vertice3,o_vertice4)

    vertice1 = o_vertice1  @ rot_x @ rot_y @ rot_z
    vertice2 = o_vertice2  @ rot_x @ rot_y @ rot_z
    vertice3 = o_vertice3  @ rot_x @ rot_y @ rot_z
    vertice4 = o_vertice4  @ rot_x @ rot_y @ rot_z


    pts_3d_after = np.array([vertice1,vertice2,vertice3,vertice4])
    print(f"pts_3d_after is {pts_3d_after}")
    print(f"pts_2d is {pts_2d}")
 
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
def triangle_centroid(vertice):
    return 
print(goal_detector(img))
