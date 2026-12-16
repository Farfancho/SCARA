
import mujoco
import mujoco.viewer
import numpy as np
import time

from zeroCalibration import (
    calibrate_zero,
    mujoco_to_geometric,
    geometric_to_mujoco
)

def set_motor_position(model, data, calibration, motor_name, theta):

    offset = calibration[motor_name]["offset"]
    sign = calibration[motor_name]["sign"]

    q = geometric_to_mujoco(theta, offset, sign)

    actuator_id = model.actuator(motor_name).id

    data.ctrl[actuator_id] = q

def get_motor_position(data, calibration, motor_name):

    offset = calibration[motor_name]["offset"]
    sign = calibration[motor_name]["sign"]

    q = data.joint(motor_name).qpos[0]

    theta = mujoco_to_geometric(q, offset, sign)

    return theta

def main():

    # Inicializar el modelo
    model = mujoco.MjModel.from_xml_path(
        "scara_model/scene.xml"
    )

    data = mujoco.MjData(model)

    mujoco.mj_forward(model, data)

    # Calibrar el robot
    calibration = calibrate_zero(model)

    # Configurar la simulacion
    dt = model.opt.timestep

    command_sent = False

    # Abrir el visualizador
    with mujoco.viewer.launch_passive(model, data) as viewer:

        while viewer.is_running():

            step_start = time.perf_counter()

            # Enviar referencias despues de 2 segundos
            if data.time >= 2.0 and not command_sent:

                set_motor_position(
                    model, data, calibration,
                    "motor_left", np.radians(80)
                )

                set_motor_position(
                    model, data, calibration,
                    "motor_right", np.radians(100)
                )

                command_sent = True

            # Avanzar la simulacion
            mujoco.mj_step(model, data)

            # Actualizar el visualizador
            viewer.sync()

            # Sincronizar con el tiempo real
            remaining_time = dt - (
                time.perf_counter() - step_start
            )

            if remaining_time > 0:
                time.sleep(remaining_time)

    # Consultar posiciones finales
    theta_left = get_motor_position(
        data, calibration, "motor_left"
    )

    theta_right = get_motor_position(
        data, calibration, "motor_right"
    )

    print("Motor izquierdo:", np.degrees(theta_left))
    print("Motor derecho:", np.degrees(theta_right))

if __name__ == "__main__":

    main()
