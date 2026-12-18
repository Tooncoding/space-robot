import cv2
import numpy as np
import math

img = cv2.imread("/home/zhangqj/Documents/space_robot_group_work/space-robot/first_frame.jpg")

def black_pixel(x, y, r=3): #check if the pixel belongs to black or not, if there is red near by within a radius of r, then it is red (sometimes it detects right corner but wrong color)
    h, w = img.shape[:2]
    patch = img[max(y-r, 0):min(y+r+1, h), max(x-r, 0):min(x+r+1, w)]
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)

    # If red is nearby → this corner belongs to the red face, not black
    red = cv2.inRange(hsv, (0, 110, 60), (10, 255, 255)) | \
          cv2.inRange(hsv, (165, 110, 60), (180, 255, 255))
    if cv2.countNonZero(red) > 0:
        return False

    # Otherwise check for dark/black pixels in the patch
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    return cv2.countNonZero(cv2.inRange(gray, 0, 60)) > 0

def cal_distance(pix1,pix2):
    return math.sqrt(((pix1[0]-pix2[0])**2)+((pix1[1]-pix2[1])**2))

def goal_detector(img): #recieve the bgr image and output translation & rotational matrix to the target origin (triagle centroid in this case)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Red front face mask
    red_mask = cv2.inRange(hsv, (0, 120, 70), (6, 255, 255)) | \
            cv2.inRange(hsv, (165, 120, 70), (180, 255, 255))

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
    hull = cv2.convexHull(cnt)
    approx = cv2.approxPolyDP(hull, 0.015 * cv2.arcLength(hull, True), True) #use the convex hull to connect five points together
    
    pts_2d = approx.reshape(-1, 2).astype(np.float32)
    black_list = []
    red_list = []
    print("pts 2d original: ",pts_2d)
    for pt in pts_2d: #separate points into black list and red list
        print(pt[0],pt[1])
        if black_pixel(int(pt[0]),int(pt[1])) == True:
            black_list.append([int(pt[0]),int(pt[1])])
        else:
            red_list.append([int(pt[0]),int(pt[1])])
    print("black_list is : ",black_list)
    print("red_list is: ",red_list)  
    red_list_copy = red_list.copy() 
    red_idx = [0,1,2]
    red_idx_copy = red_idx.copy()
    for black in black_list: #for each black point calculate the distance to the red point so we can find the opposite vertice first
        total_dis = []
        for red in red_list:
            total_dis.append(cal_distance(black,red))
        closest_pix_idx = total_dis.index(min(total_dis))

        print(f"total distacne is {total_dis}")
        red_idx_copy.remove(closest_pix_idx)
        print(f"the closest pix is {closest_pix_idx}")
    opposite_red = red_list[red_idx_copy[0]]
    red_list_copy.remove(opposite_red)
    print(f"red_list_copy is {red_list_copy}")
    angle_list = []
    for red in red_list_copy: #order the red vertices clockwise by the angle. lower angle reach first 
        angle = np.arctan2(red[1] - opposite_red[1], red[0] - opposite_red[0])
        angle_list.append(angle)
    print("opposite red is: ",opposite_red)

    total_dis1 = []
    total_dis2 = []
    for black in black_list: #match the black pixel with their closest red vertices
        r_min = red_list_copy[angle_list.index(min(angle_list))]
        total_dis1.append(cal_distance(black,r_min))
    for black in black_list:
        r_max = red_list_copy[angle_list.index(max(angle_list))]
        total_dis2.append(cal_distance(black,r_max))
    
    
    fovy_deg = 30 #hardcoded (cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "rgb_camera" ,fovy_deg = model.cam_fovy[cam_id])
    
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

    #This is the vertice list built before rotation
    o_vertice_list = [np.array([0, 0, 0.1]),np.array([0.0968, 0.05, 0.1]),np.array([0, 0.1, 0.1]),np.array([0, 0.1, 0]),np.array([0.0968, 0.05, 0]),np.array([0.645,0.05,0.1])]
    for i in range(len(o_vertice_list)):
        o_vertice_list[i] = o_vertice_list[i] - np.array([0.645,0.05,0.1]) #turn the centroid to be the origin 
    print(f"new o list is {o_vertice_list}")
    #if look at "fisrt_frame.jpg", the first element is left red point , the second is the top red, the third point is the right red, the fourth point is black point on the right the fifth element is the black point on the top, last one is centroid
    o_vertice1 = o_vertice_list[0]
    o_vertice2 = o_vertice_list[1]
    o_vertice3 = o_vertice_list[2]
    o_vertice4 = o_vertice_list[3]
    o_vertice5 = o_vertice_list[4]
    o_centroid = o_vertice_list[5]

    rot_x = np.array([[1,0,0],[0,np.cos(alpha),-np.sin(alpha)],[0,np.sin(alpha),np.cos(alpha)]])
    rot_y = np.array([[np.cos(beta),0,np.sin(beta)],[0,1,0],[-np.sin(beta),0,np.cos(beta)]])
    rot_z = np.array([[np.cos(gamma),-np.sin(gamma),0],[np.sin(gamma),np.cos(gamma),0],[0,0,1]])

    
    pts_2d[0] = opposite_red 
    pts_2d[1] = red_list_copy[angle_list.index(min(angle_list))]
    pts_2d[2] = red_list_copy[angle_list.index(max(angle_list))]
    pts_2d[3] = black_list[total_dis2.index(min(total_dis2))]
    pts_2d[4] = black_list[total_dis1.index(min(total_dis1))]
    pts_2d = np.append(pts_2d,triangle_centroid(red_list))
    print(f"pts 2d is {pts_2d}")
    print(o_vertice1,o_vertice2,o_vertice3,o_vertice4,o_vertice5)

    #transform all vertices after rotation to the current pos 
    vertice1 = o_vertice1  @ rot_x @ rot_y @ rot_z
    vertice2 = o_vertice2  @ rot_x @ rot_y @ rot_z
    vertice3 = o_vertice3  @ rot_x @ rot_y @ rot_z
    vertice4 = o_vertice4  @ rot_x @ rot_y @ rot_z
    vertice5 = o_vertice5  @ rot_x @ rot_y @ rot_z
    centroid = o_centroid  @ rot_x @ rot_y @ rot_z


    pts_3d_after = np.array([vertice1,vertice2,vertice3,vertice4,vertice5,centroid])
    print(f"pts_3d_after is {pts_3d_after}")
    print(f"pts_2d is {pts_2d}")
 
    pts_3d_after = np.ascontiguousarray(pts_3d_after, dtype=np.float32).reshape(-1, 3)
    pts_2d = np.ascontiguousarray(pts_2d, dtype=np.float32).reshape(-1, 2)

    # Use RANSAC to obtain the useful points for PnP calculation, making the estimation stable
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
def triangle_centroid(vertices):
    cen_x = int((vertices[0][0]+vertices[1][0]+vertices[2][0])/len(vertices))
    cen_y = int((vertices[0][1]+vertices[1][1]+vertices[2][1])/len(vertices))
    return [cen_x,cen_y]

print(goal_detector(img))
