"""Interactive servicer and target satellite with folding solar wings."""

import argparse
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer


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
        "left_joint1": 0.2,
        "left_joint2": 0.2,
        "left_joint4": 1.57,
        "right_joint1": -0.2,
        "right_joint2": -0.2,
        "right_joint4": 1.57,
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
        while viewer.is_running():
            step_start = time.monotonic()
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
            tick += 1
            if tick % 4 == 0:
                viewer.sync()
            time.sleep(max(0, model.opt.timestep - (time.monotonic() - step_start)))


if __name__ == "__main__":
    main()
