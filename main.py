import numpy as np
import matplotlib.pyplot as plt

# Constants
G = 6.67430e-11  # Gravitational constant
AU = 1.496e11    # Astronomical unit (m)
YEAR = 365.25 * 24 * 3600  # Year in seconds

# Simulation parameters
num_bodies = 3
time_step = 3600 * 24  # One day in seconds
total_time = 5 * YEAR
num_steps = int(total_time / time_step)

# Initial conditions (example data)
masses = np.array([1.989e30, 3.3011e23, 5.972e24])  # Masses of Sun, Mercury, Earth (kg)
positions = np.array([
    [0.0, 0.0, 0.0],  # Sun at origin
    [0.387 * AU, 0.0, 0.0],  # Mercury
    [1.0 * AU, 0.0, 0.0]   # Earth
])
velocities = np.array([
    [0.0, 0.0, 0.0],  # Sun (stationary)
    [0.0, 47400, 0.0],  # Mercury
    [0.0, 29780, 0.0]   # Earth
])

# Store trajectory data
trajectory = np.zeros((num_steps, num_bodies, 3))
trajectory[0] = positions

# Simulation loop
for i in range(1, num_steps):
    forces = np.zeros((num_bodies, 3))
    for j in range(num_bodies):
        for k in range(num_bodies):
            if j != k:
                r = positions[k] - positions[j]
                dist = np.linalg.norm(r)
                force_magnitude = G * masses[j] * masses[k] / dist**2
                force = force_magnitude * r / dist
                forces[j] += force

    # Update velocities and positions using Euler method
    accelerations = forces / masses[:, np.newaxis]
    velocities += accelerations * time_step
    positions += velocities * time_step

    trajectory[i] = positions

# Plotting the trajectories
fig = plt.figure(figsize=(8, 8))
ax = fig.add_subplot(111, projection='3d')

for i in range(num_bodies):
    x = trajectory[:, i, 0]
    y = trajectory[:, i, 1]
    z = trajectory[:, i, 2]
    ax.plot(x, y, z, label=f'Body {i+1}')

ax.set_xlabel('X (m)')
ax.set_ylabel('Y (m)')
ax.set_zlabel('Z (m)')
ax.set_title('Celestial Body Trajectories')
ax.legend()
plt.show()