import numpy as np
import mujoco
import time
import mujoco.viewer

#from kinematics import forward_kinematics
import kinematics
from zeroCalibration import calibrate_zero
from jointControl import get_motor_position

def compare_kinematics(data, calibration):

    theta_left = get_motor_position(data, calibration, "motor_left")

    theta_right = get_motor_position(data, calibration, "motor_right")

    P_calculated = kinematics.forward_kinematics(theta_left, theta_right)

    P_simulated = data.site("closing_end_effector_1").xpos[:2].copy()

    error = np.linalg.norm(P_calculated - P_simulated)

    return error

if __name__ == "__main__":

    model = mujoco.MjModel.from_xml_path("scara_model/scene.xml")
    data = mujoco.MjData(model)

    mujoco.mj_forward(model, data)

    calibration = calibrate_zero(model)

    last_report = 0.0 

    with mujoco.viewer.launch_passive(model, data) as viewer:

        while viewer.is_running():

            step_start = time.monotonic()

            mujoco.mj_step(model, data)

            if step_start - last_report >= 0.5:

                mujoco.mj_forward(model, data)

                error = compare_kinematics(
                    data, calibration
                )

                print(f"Error: {error * 1000:.6f} mm")

                last_report = step_start

            viewer.sync()

            elapsed = time.monotonic() - step_start

            time.sleep(
                max(0, model.opt.timestep - elapsed)
            )

    A = np.array([-kinematics.BASE_DISTANCE / 2, 0])

    P = np.array([0.0, 0.150])

    r_left = P - A

    d_left = np.linalg.norm(r_left)

    alpha_left = np.arctan2(r_left[1], r_left[0])

    print("Vector r:", r_left)
    print("Distancia:", d_left)
    print("Ángulo alpha:", np.degrees(alpha_left))

    cos_beta_left = (
    d_left**2 + kinematics.L1**2 - kinematics.L3**2
    ) / (2 * d_left * kinematics.L1)

    beta_left = np.arccos(cos_beta_left)

    print("Beta izquierdo:", np.degrees(beta_left))

