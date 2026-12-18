import cv2
import numpy as np
import math

img = cv2.imread("/home/zhangqj/Documents/space_robot_group_work/space-robot/fourth_frame.jpg")

def triangle_centroid(vertices):
    cen_x = (vertices[0][0]+vertices[1][0]+vertices[2][0])/len(vertices)
    cen_y = (vertices[0][1]+vertices[1][1]+vertices[2][1])/len(vertices)
    return [cen_x,cen_y]

def sort_by_angle(pts, c):
    """Sort N points clockwise around center c (works for both 2D and 3D )."""
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    return pts[np.argsort(ang)]

def goal_detector(img): #recieve the bgr image and output translation & rotational matrix to the target origin (triagle centroid in this case)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Red front face mask
    red_mask = cv2.inRange(hsv, (0, 120, 70), (6, 255, 255)) | \
            cv2.inRange(hsv, (165, 120, 70), (180, 255, 255))


    kernel = np.ones((5, 5), np.uint8)
    red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)

   
    ys, xs = np.where(red_mask > 0)
    if len(xs) == 0:
        raise RuntimeError("No red triangle found")

    x0, x1 = max(xs.min() - 15, 0), min(xs.max() + 15, img.shape[1])
    y0, y1 = max(ys.min() - 15, 0), min(ys.max() + 15, img.shape[0])

    roi_mask = np.zeros_like(red_mask)
    roi_mask[y0:y1, x0:x1] = red_mask[y0:y1, x0:x1]

    contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cnt = max(contours, key=cv2.contourArea)
    
    approx = cv2.approxPolyDP(cnt, 0.03 * cv2.arcLength(cnt, True), True) #use the convex hull to connect five points together
    
    pts_2d = approx.reshape(-1, 2).astype(np.float32)
    print("detected pts 2d is :",pts_2d)
    

    pts_2d = sort_by_angle(pts_2d,triangle_centroid(pts_2d))
    print("sorted 2d is :",pts_2d)
    pts_2d = np.append(pts_2d,triangle_centroid(pts_2d))
    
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
    o_vertice_list = [np.array([0, 0, 0.1]),np.array([0.0968, 0.05, 0.1]),np.array([0, 0.1, 0.1]),np.array([0.645,0.05,0.1])]
    for i in range(len(o_vertice_list)):
        o_vertice_list[i] = o_vertice_list[i] - np.array([0.645,0.05,0.1]) #turn the centroid to be the origin 
    print(f"new o list is {o_vertice_list}")
    #if look at "fisrt_frame.jpg", the first element is left red point , the second is the top red, the third point is the right red, last one is centroid
    o_vertice1 = o_vertice_list[0]
    o_vertice2 = o_vertice_list[1]
    o_vertice3 = o_vertice_list[2]
    o_centroid = o_vertice_list[-1]

    rot_x = np.array([[1,0,0],[0,np.cos(alpha),-np.sin(alpha)],[0,np.sin(alpha),np.cos(alpha)]])
    rot_y = np.array([[np.cos(beta),0,np.sin(beta)],[0,1,0],[-np.sin(beta),0,np.cos(beta)]])
    rot_z = np.array([[np.cos(gamma),-np.sin(gamma),0],[np.sin(gamma),np.cos(gamma),0],[0,0,1]])

    print(o_vertice1,o_vertice2,o_vertice3)

    #transform all vertices after rotation to the current pos 
    vertice1 = o_vertice1  @ rot_x @ rot_y @ rot_z
    vertice2 = o_vertice2  @ rot_x @ rot_y @ rot_z
    vertice3 = o_vertice3  @ rot_x @ rot_y @ rot_z
    centroid = o_centroid  @ rot_x @ rot_y @ rot_z


    pts_3d_after = np.array([vertice1,vertice2,vertice3])
    pts_3d_after = sort_by_angle(pts_3d_after,centroid)

    print(f"pts_3d_after is {pts_3d_after}")
    print(f"pts_2d is {pts_2d}")
    pts_3d_after = np.append(pts_3d_after,centroid)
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

print(goal_detector(img))
