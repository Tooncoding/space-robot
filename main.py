"""Interactive servicer and target satellite with folding solar wings."""

import argparse
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import cv2
import os 
save_dir = "/home/zhangqj/Pictures"
os.makedirs(save_dir, exist_ok=True)


MODEL_PATH = Path(__file__).with_name("satellite_dual_arm.xml")


def set_joint_target(model, data, joint_name, angle):
    joint_id = model.joint(joint_name).id
    data.qpos[model.jnt_qposadr[joint_id]] = angle
    data.ctrl[model.actuator(joint_name).id] = angle


def smoothstep(value):
    return value * value * (3 - 2 * value)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Animate arm joints, grippers, and target solar wings",
    )
    parser.add_argument(
        "--folded",
        action="store_true",
        help="Start with the target satellite's solar wings folded",
    )
    args = parser.parse_args()

    model = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    data = mujoco.MjData(model)

    # The Rizon4 home pose folds joint 4; both arms use the vendor joint layout.
    initial_angles = {
        "left_joint1": 0.23,
        "left_joint2": 0.0942,
        "left_joint3": 0.611,
        "left_joint4": 1.14,
        "left_joint5": -0.183,
        "left_joint6" : 2.67,
        "left_joint7" : 0.0611,
        "right_joint1": 0.346,
        "right_joint2": -0.33,
        "right_joint3": 0.153,
        "right_joint4": 1.47,
        "right_joint5": -0.672,
        "right_joint6" : 3.37,
        "right_joint7" : 0.214,
    }
    for side in ("left", "right"):
        for finger in range(1, 4):
            initial_angles[f"{side}_finger{finger}_bend"] = 0.0
    for wing in ("plus", "minus"):
        initial_angles[f"target_{wing}_wing_root"] = 1.5 if args.folded else 0.0
        initial_angles[f"target_{wing}_wing_fold1"] = 3.1 if args.folded else 0.0
        initial_angles[f"target_{wing}_wing_fold2"] = -3.1 if args.folded else 0.0
    for joint_name, angle in initial_angles.items():
        set_joint_target(model, data, joint_name, angle)
    mujoco.mj_forward(model, data)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        with viewer.lock():
            viewer.cam.lookat[:] = (1.25, 0, 0)
            viewer.cam.distance = 7.2
            viewer.cam.azimuth = 145
            viewer.cam.elevation = -28

        tick = 0
        time_start = time.monotonic()
        while viewer.is_running():
              
            step_start = time.monotonic()

   

            sensor_id_mid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "my_rf_mid")
            sensor_id_left = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "my_rf_left")
            sensor_id_right = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, "my_rf_right")

            # Get data address and width
            adr_mid = model.sensor_adr[sensor_id_mid]
            dim_mid = model.sensor_dim[sensor_id_mid]
            adr_left = model.sensor_adr[sensor_id_left]
            dim_left = model.sensor_dim[sensor_id_left]
            adr_right = model.sensor_adr[sensor_id_right]
            dim_right = model.sensor_dim[sensor_id_right]
        
            if args.demo:
                t = data.time
                data.ctrl[model.actuator("left_joint2").id] = (
                    initial_angles["left_joint2"] + 0.35 * math.sin(0.7 * t)
                )
                data.ctrl[model.actuator("right_joint4").id] = (
                    initial_angles["right_joint4"] + 0.4 * math.sin(0.5 * t)
                )
                closure = 0.5 * (1 - math.cos(1.1 * t))
                for side in ("left", "right"):
                    for finger in range(1, 4):
                        data.ctrl[model.actuator(f"{side}_finger{finger}_bend").id] = 0.95 * closure
                wing_phase = 0.5 * (
                    1 - math.cos(0.45 * t + (math.pi if args.folded else 0.0))
                )
                panel_fold = smoothstep(min(1.0, 2 * wing_phase))
                root_fold = smoothstep(max(0.0, 2 * wing_phase - 1))
                for wing in ("plus", "minus"):
                    data.ctrl[model.actuator(f"target_{wing}_wing_root").id] = 1.5 * root_fold
                    data.ctrl[model.actuator(f"target_{wing}_wing_fold1").id] = 3.1 * panel_fold
                    data.ctrl[model.actuator(f"target_{wing}_wing_fold2").id] = -3.1 * panel_fold


            mujoco.mj_step(model, data)
            cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "rgb_camera")
            print("Camera world pos:", data.cam_xpos[cam_id])
            # Read distance value
            distance_mid = data.sensordata[adr_mid:adr_mid + dim_mid].copy()
            distance_left = data.sensordata[adr_left:adr_left + dim_left].copy()
            distance_right = data.sensordata[adr_right:adr_right + dim_right].copy()
            print("Distance:", distance_mid[0])
            print("Distance:", distance_left[0])
            print("Distance:", distance_right[0])
            time_check = time.monotonic()
            print(f"time passed : {time_check - time_start}")
            opt = mujoco.MjvOption()
            if time_check - time_start > 3:
                print("pass")
    
                opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False   
                viewer.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = False


            tick += 1
            if tick % 4 == 0:
                viewer.sync()
            if tick > 5000:
                with mujoco.Renderer(model, height=480, width=640) as renderer:
                    renderer.update_scene(data, camera="left_rgb_camera",scene_option = opt)    # uses the viewer's pose
                    renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
                    first_frame = renderer.render().copy()     # .copy() is important
                    print(f"first_frame.shape is",first_frame.shape)
                    rows, cols, _ = first_frame.shape
                    first_frame_rgb =cv2.cvtColor(first_frame, cv2.COLOR_BGR2RGB)
                    filename = os.path.join(save_dir, f"fifth_frame.jpg")
                    cv2.imwrite(filename, first_frame_rgb)
                    break
                
         
         
            time.sleep(max(0, model.opt.timestep - (time.monotonic() - step_start)))
        #TODO: use PnP algo from opencv to estimate the real coordinate of the target 

if __name__ == "__main__":
    main()
