import numpy as np

BASE_DISTANCE = 0.130
L1 = 0.100
L2 = 0.100
L3 = 0.110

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

if __name__ == "__main__":

    theta_left = np.radians(71.33)
    theta_right = np.radians(107.39)

    P = forward_kinematics(theta_left, theta_right)

    print("Posición del efector:", P)