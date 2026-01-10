import numpy as np

inertias = np.array([
    0.004, 0.012, 0.020, 0.024, 0.028
])

NATURAL_FREQ = 10 * 2.0 * 3.1415926535  # 10Hz
DAMPING_RATIO = 2.0

stiffness = inertias * (NATURAL_FREQ ** 2)
damping = 2.0 * DAMPING_RATIO * inertias * NATURAL_FREQ

print("Joint Stiffnesses:")
print(stiffness)
print("Joint Dampings:")
print(damping)