import numpy as np

def step_resolution(steps_per_rev, microstepping, ratio):
    
    resolution = (2 * np.pi) / (steps_per_rev * microstepping * ratio)

    return resolution

def angle_to_steps(resolution, angle):
    steps = round(angle / resolution)
    return steps

def steps_to_angle(steps, resolution):
    angle = steps * resolution
    return angle


if __name__ == "__main__":

    resolution = step_resolution(200, 16, 4)

    angle_desired = np.radians(5)

    steps = angle_to_steps(
        angle_desired, resolution
    )

    angle_commanded = steps_to_angle(
        steps, resolution
    )

    error = angle_desired - angle_commanded

    print("Angulo deseado:", np.degrees(angle_desired))
    print("Pulsos:", steps)
    print("Angulo comandado:", np.degrees(angle_commanded))
    print("Error:", np.degrees(error))

