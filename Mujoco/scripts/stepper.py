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

def get_estimated_position (initial_angle, step_count, resolution):
    displacement = steps_to_angle (step_count, resolution)
    position = displacement + initial_angle
    return position

def get_remaining_steps(initial_angle, target_angle, resolution, step_count):
    displacement = target_angle - initial_angle
    target_count = angle_to_steps(displacement , resolution)
    remaining_steps = target_count - step_count
    return remaining_steps

def compute_frequency(steps, duration):
    frequency = abs(steps) / duration
    return frequency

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

    initial_angle = np.radians(30)

    step_count = 0

    step_count += 1000

    position = get_estimated_position(
        initial_angle, step_count, resolution
    )

    print("\nContador:", step_count)
    print("Posicion estimada:", np.degrees(position))
    step_count -= 400

    position = get_estimated_position(
        initial_angle, step_count, resolution
    )

    print("Contador:", step_count)
    print("Posicion estimada:", np.degrees(position))

