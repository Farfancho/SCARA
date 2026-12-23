import mujoco
import numpy as np

def calibrate_zero(model):

    # Crear un estado independiente
    data = mujoco.MjData(model)

    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)

    # Identificar las articulaciones
    motor_right_id = model.joint("motor_right").id
    elbow_right_id = model.joint("elbow_right").id

    motor_left_id = model.joint("motor_left").id
    elbow_left_id = model.joint("elbow_left").id

    # Obtener posiciones cartesianas
    motor_right = data.xanchor[motor_right_id]
    elbow_right = data.xanchor[elbow_right_id]

    motor_left = data.xanchor[motor_left_id]
    elbow_left = data.xanchor[elbow_left_id]

    # Calcular los vectores de las barras
    vector_right = elbow_right - motor_right
    vector_left = elbow_left - motor_left

    # Calcular los offsets angulares
    offset_right = np.arctan2(
        vector_right[1], vector_right[0]
    )

    offset_left = np.arctan2(
        vector_left[1], vector_left[0]
    )

    # Obtener los sentidos de rotacion
    sign_right = np.sign(data.xaxis[motor_right_id][2])
    sign_left = np.sign(data.xaxis[motor_left_id][2])

    # Corregir el offset si la referencia no es cero
    q0_right = data.joint("motor_right").qpos[0]
    q0_left = data.joint("motor_left").qpos[0]

    offset_right = offset_right - sign_right * q0_right
    offset_left = offset_left - sign_left * q0_left

    # Organizar los resultados
    calibration = {
        "motor_right": {
            "offset": offset_right,
            "sign": sign_right
        },
        "motor_left": {
            "offset": offset_left,
            "sign": sign_left
        }
    }

    return calibration

def mujoco_to_geometric(q, offset, sign):

    theta = offset + sign * q

    return theta

def geometric_to_mujoco(theta, offset, sign):

    q = (theta - offset) / sign

    return q

def get_passive_calibration(model, data, motor_name, elbow_name):
    motor_id = model.joint(motor_name).id
    elbow_id = model.joint(elbow_name).id

    A = data.xanchor[motor_id][:2]
    C = data.xanchor[elbow_id][:2]
    P = data.site("closing_end_effector_1").xpos[:2]

    v1 = C - A
    theta = np.arctan2(v1[1], v1[0])

    v2 = P - C
    rho = np.arctan2(v2[1], v2[0])

    gamma = rho - theta

    sign = np.sign(data.xaxis[elbow_id][2])

    qpos_address = model.jnt_qposadr[elbow_id]
    q = data.qpos[qpos_address]

    offset = gamma - sign * q

    return offset, sign 

def calibrate_passive_joints(model):

    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    calibration = {}

    calibration["elbow_left"] = get_passive_calibration(
        model, data, "motor_left", "elbow_left"
    )

    calibration["elbow_right"] = get_passive_calibration(
        model, data, "motor_right", "elbow_right"
    )

    return calibration

if __name__ == "__main__":

    model = mujoco.MjModel.from_xml_path(
        "scara_model/scene.xml"
    )

    calibration = calibrate_zero(model)

    # Mostrar parametros de calibracion
    print("\n--- CALIBRACION ---")

    print(
        "Offset derecho:",
        np.degrees(calibration["motor_right"]["offset"])
    )

    print(
        "Offset izquierdo:",
        np.degrees(calibration["motor_left"]["offset"])
    )

    print(
        "Signo derecho:",
        calibration["motor_right"]["sign"]
    )

    print(
        "Signo izquierdo:",
        calibration["motor_left"]["sign"]
    )

    passive_calibration = calibrate_passive_joints(model)

    for name, (offset, sign) in passive_calibration.items():

        print(name)
        print("Offset:", np.degrees(offset))
        print("Sign:", sign)
