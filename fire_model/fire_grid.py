"""
Fire Grid – Cellular automata fire spread simulation.
Overlays a discrete grid on the 2D map. Each cell tracks temperature,
fuel, smoke density, and burning state. Wind biases spread direction.
"""

import math
import random
import numpy as np


class FireGrid:
    """Physics-based fire spread using cellular automata."""

    def __init__(self, config):
        fire_cfg = config['fire']
        env_cfg = config['environment']

        self.map_width = env_cfg['width']
        self.map_height = env_cfg['height']
        self.cell_size = fire_cfg['cell_size']

        self.cols = self.map_width // self.cell_size
        self.rows = self.map_height // self.cell_size

        # Fire parameters
        self.ignition_prob = fire_cfg['ignition_probability']
        self.fuel_burn_rate = fire_cfg['fuel_burn_rate']
        self.temp_decay = fire_cfg['temperature_decay']
        self.smoke_prod_rate = fire_cfg['smoke_production_rate']
        self.smoke_decay = fire_cfg['smoke_decay']
        self.max_temp = fire_cfg['max_temperature']
        self.initial_fuel = fire_cfg['initial_fuel']
        self.num_ignition = fire_cfg['ignition_points']
        self.ignition_delay = fire_cfg['ignition_delay']

        # Wind
        wind_cfg = fire_cfg['wind']
        self.wind_base = np.array(wind_cfg['base_direction'], dtype=np.float64)
        self.wind_var_speed = wind_cfg['variation_speed']
        self.wind_strength = wind_cfg['strength']
        self.wind_angle_offset = 0.0  # Slowly varying angle

        # Grid arrays
        self.temperature = np.zeros((self.rows, self.cols), dtype=np.float64)
        self.fuel = np.full((self.rows, self.cols), self.initial_fuel, dtype=np.float64)
        self.smoke = np.zeros((self.rows, self.cols), dtype=np.float64)
        self.burning = np.zeros((self.rows, self.cols), dtype=bool)

        # Internal frame counter
        self._frame = 0
        self._ignited = False

        # Tree cluster centers (set externally via set_tree_clusters)
        self._cluster_centers = []

        # Pre-compute neighbor offsets (8-connected)
        self._neighbors = [(-1, -1), (-1, 0), (-1, 1),
                           (0, -1),           (0, 1),
                           (1, -1),  (1, 0),  (1, 1)]

    def set_tree_clusters(self, forest_map):
        """Store tree cluster center positions for fire ignition."""
        # Estimate cluster centers from tree positions by sampling
        # We pick positions of trees that are near the densest areas
        from collections import defaultdict
        grid = defaultdict(list)
        bucket_size = 150
        for tree in forest_map.trees:
            key = (int(tree.x / bucket_size), int(tree.y / bucket_size))
            grid[key].append(tree)
        # Find the buckets with the most trees (those are cluster centers)
        sorted_buckets = sorted(grid.items(), key=lambda kv: len(kv[1]), reverse=True)
        for key, trees in sorted_buckets[:30]:
            cx = sum(t.x for t in trees) / len(trees)
            cy = sum(t.y for t in trees) / len(trees)
            self._cluster_centers.append((cx, cy))

    def _ignite_fires(self):
        """Ignite fires at or near tree cluster borders."""
        if self._cluster_centers:
            # Pick random cluster centers to ignite
            targets = random.sample(
                self._cluster_centers,
                min(self.num_ignition, len(self._cluster_centers))
            )
            for cx, cy in targets:
                # Offset slightly toward border of cluster (not dead center)
                ox = cx + random.gauss(0, 30)
                oy = cy + random.gauss(0, 30)
                c = int(max(1, min(self.cols - 2, ox / self.cell_size)))
                r = int(max(1, min(self.rows - 2, oy / self.cell_size)))
                self.burning[r, c] = True
                self.temperature[r, c] = self.max_temp
                # Also ignite a few neighbors for a visible start
                for dr, dc in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < self.rows and 0 <= nc < self.cols:
                        self.burning[nr, nc] = True
                        self.temperature[nr, nc] = self.max_temp * 0.7
        else:
            # Fallback: random ignition
            for _ in range(self.num_ignition):
                r = random.randint(5, self.rows - 6)
                c = random.randint(5, self.cols - 6)
                self.burning[r, c] = True
                self.temperature[r, c] = self.max_temp
        self._ignited = True

    def get_wind_vector(self):
        """Return current wind vector (slowly varying)."""
        angle = self.wind_angle_offset
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        wx = self.wind_base[0] * cos_a - self.wind_base[1] * sin_a
        wy = self.wind_base[0] * sin_a + self.wind_base[1] * cos_a
        mag = math.sqrt(wx * wx + wy * wy)
        if mag > 0:
            wx /= mag
            wy /= mag
        return wx, wy

    def update(self, dt=1.0):
        """Advance fire simulation by one step."""
        self._frame += 1

        # Delay ignition
        if not self._ignited:
            if self._frame >= self.ignition_delay:
                self._ignite_fires()
            return

        # Slowly vary wind
        self.wind_angle_offset += self.wind_var_speed * dt

        wind_x, wind_y = self.get_wind_vector()

        # Copy burning state for simultaneous update
        new_burning = self.burning.copy()

        for r in range(self.rows):
            for c in range(self.cols):
                if self.burning[r, c]:
                    # --- Burn current cell ---
                    self.fuel[r, c] = max(0.0, self.fuel[r, c] - self.fuel_burn_rate * dt)
                    self.smoke[r, c] = min(1.0, self.smoke[r, c] + self.smoke_prod_rate * dt)

                    if self.fuel[r, c] <= 0:
                        self.temperature[r, c] = max(0.0, self.temperature[r, c] - self.temp_decay * self.max_temp * dt)
                        if self.temperature[r, c] <= 0:
                            new_burning[r, c] = False
                    else:
                        self.temperature[r, c] = min(self.max_temp, self.temperature[r, c] + 10 * dt)

                    # --- Try to spread to neighbors ---
                    for dr, dc in self._neighbors:
                        nr, nc = r + dr, c + dc
                        if 0 <= nr < self.rows and 0 <= nc < self.cols:
                            if not self.burning[nr, nc] and self.fuel[nr, nc] > 0:
                                # Wind bias: direction from current to neighbor
                                dir_x = dc  # column = x direction
                                dir_y = dr  # row = y direction
                                wind_dot = wind_x * dir_x + wind_y * dir_y
                                wind_bias = max(0, wind_dot) * self.wind_strength

                                prob = self.ignition_prob + wind_bias
                                if random.random() < prob * dt:
                                    new_burning[nr, nc] = True
                                    self.temperature[nr, nc] = self.max_temp * 0.5

                # Smoke decays everywhere
                if self.smoke[r, c] > 0:
                    self.smoke[r, c] = max(0.0, self.smoke[r, c] - self.smoke_decay * dt)

        self.burning = new_burning

    def get_temperature_at(self, x, y):
        """Get fire temperature at world coordinates."""
        c = int(x / self.cell_size)
        r = int(y / self.cell_size)
        if 0 <= r < self.rows and 0 <= c < self.cols:
            return self.temperature[r, c]
        return 0.0

    def get_smoke_at(self, x, y):
        """Get smoke density at world coordinates."""
        c = int(x / self.cell_size)
        r = int(y / self.cell_size)
        if 0 <= r < self.rows and 0 <= c < self.cols:
            return self.smoke[r, c]
        return 0.0

    def get_temperature_gradient(self, x, y, delta=1.0):
        """Estimate spatial temperature gradient at a point."""
        t_center = self.get_temperature_at(x, y)
        t_right = self.get_temperature_at(x + delta * self.cell_size, y)
        t_up = self.get_temperature_at(x, y + delta * self.cell_size)
        grad_x = (t_right - t_center) / (delta * self.cell_size)
        grad_y = (t_up - t_center) / (delta * self.cell_size)
        return math.sqrt(grad_x ** 2 + grad_y ** 2)

    def is_fire_active(self):
        """Check if any cells are still burning."""
        return np.any(self.burning)

    @property
    def active_cells(self):
        """Count of actively burning cells."""
        return int(np.sum(self.burning))
