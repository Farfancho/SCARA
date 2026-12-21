import numpy as np
import mujoco
import mujoco.viewer

import time
import sys
import select

import kinematics
import jointControl
import zeroCalibration

def set_cartesian_position(model, data, calibration, P):

    theta_left, theta_right = kinematics.inverse_kinematics(P)

    jointControl.set_motor_position(
        model, data, calibration,
        "motor_left", theta_left
    )

    jointControl.set_motor_position(
        model, data, calibration,
        "motor_right", theta_right
    )

    return theta_left, theta_right

if __name__ == "__main__":

    model = mujoco.MjModel.from_xml_path(
        "scara_model/scene.xml"
    )

    data = mujoco.MjData(model)

    mujoco.mj_forward(model, data)

    calibration = zeroCalibration.calibrate_zero(model)

    print("Introduce coordenadas X Y en mm.")
    print("Escribe 'pos' para consultar la posición.")
    print("Escribe 'salir' para terminar.")

    with mujoco.viewer.launch_passive(model, data) as viewer:

        while viewer.is_running():

            step_start = time.monotonic()

            ready, _, _ = select.select(
                [sys.stdin], [], [], 0
            )

            if ready:

                line = sys.stdin.readline()

                if not line:
                    break

                command = line.strip()

                if command == "salir":
                    break

                elif command == "pos":

                    mujoco.mj_forward(model, data)

                    P = data.site(
                        "closing_end_effector_1"
                    ).xpos[:2]

                    print("Posición actual (mm):", P * 1000)

                elif command:

                    try:
                        x, y = map(float, command.split())

                        P = np.array([x, y]) / 1000

                        if not np.all(np.isfinite(P)):
                            raise ValueError("Coordenadas inválidas")

                        set_cartesian_position(
                            model, data, calibration, P
                        )

                        print("Destino:", P * 1000, "mm")

                    except ValueError as error:
                        print("Error:", error)

            mujoco.mj_step(model, data)

            viewer.sync()

            elapsed = time.monotonic() - step_start

            time.sleep(
                max(0, model.opt.timestep - elapsed)
            )