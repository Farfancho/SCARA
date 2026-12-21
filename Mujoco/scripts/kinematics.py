import numpy as np

BASE_DISTANCE = 0.130
L1 = 0.100
L2 = 0.100
L3 = 0.110
WORKING_MODE_LEFT = 1
WORKING_MODE_RIGHT = -1

def get_elbow_position(motor_position, link_lenght, angle):
    dx = link_lenght * np.cos(angle)
    dy = link_lenght * np.sin(angle)

    displacement = np.array([dx,dy])

    realPos = motor_position + displacement

    return realPos

def get_end_effector_position(C, D, L3, assembly_mode): # sirve L3 o L4, la función asume que son iguales
    v = D - C
    d = np.linalg.norm(v)

    if (d > 2 * L3) or (d == 0):
        raise ValueError("Valores no validos")

    M = (C + D) / 2

    h = np.sqrt(L3**2 - (d/2)**2)

    R = np.array([ #? matriz de rotación 90° antihorarios 
        [0, -1],
        [1,  0]
    ])

    n = (R @ v) / d #* @ usada para multiplicación matricial

    P = M + assembly_mode * h * n 

    return P

def forward_kinematics(theta_left, theta_right, assembly_mode=1):
    A = np.array([-BASE_DISTANCE / 2, 0])
    B = np.array([BASE_DISTANCE / 2, 0])
    C = get_elbow_position(A, L1, theta_left)
    D = get_elbow_position(B, L2, theta_right)

    P = get_end_effector_position(C, D, L3, assembly_mode)
    
    return P

def get_motor_angle(motor_position, setpoint, arm_length, forearm_length, working_mode):
    r = setpoint - motor_position
    d = np.linalg.norm(r)
    alpha = np.atan2(r[1],r[0])

    if d > arm_length + forearm_length:
        raise ValueError("Punto demasiado lejano")

    if d < abs(arm_length - forearm_length):
        raise ValueError("Punto demasiado cercano")

    if np.isclose(d, 0, atol=1e-9):
        raise ValueError("Distancia demasiado cercana a cero")

    if working_mode not in (1, -1):
        raise ValueError("Modo de trabajo no válido")

    cos_beta = (d**2 + arm_length**2-forearm_length**2) / (2 * arm_length * d)

    cos_beta = np.clip(cos_beta, -1, 1)

    beta = np.arccos(cos_beta)

    theta = alpha + working_mode * beta

    return theta 


def inverse_kinematics(P):
    A = np.array([-BASE_DISTANCE / 2, 0])
    B = np.array([BASE_DISTANCE / 2, 0])

    theta_left = get_motor_angle( A, P, L1, L3, WORKING_MODE_LEFT)
    theta_right = get_motor_angle( B, P, L2, L3, WORKING_MODE_RIGHT)

    P_check = forward_kinematics(theta_left, theta_right)

    error = np.linalg.norm(P - P_check)

    if error > 1e-7:
        raise ValueError("Modo de ensamblaje incompatible")
    
    return theta_left, theta_right

if __name__ == "__main__":
    P_desired = np.array([0.0, 0.150])

    theta_left, theta_right = inverse_kinematics(P_desired)

    P_calculated = forward_kinematics(theta_left, theta_right)

    error = np.linalg.norm(P_desired - P_calculated)

    print("Posición deseada:", P_desired)
    print("Posición calculada:", P_calculated)
    print(f"Error: {error * 1000:.10f} mm")