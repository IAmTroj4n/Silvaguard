"""
Boids – Dynamic bird flock simulation.
Implements separation, alignment, cohesion with wind noise.
"""

import math
import random


class Bird:
    """A single bird agent in the flock."""
    __slots__ = ('x', 'y', 'vx', 'vy')

    def __init__(self, x, y, vx, vy):
        self.x = x
        self.y = y
        self.vx = vx
        self.vy = vy


class BoidFlock:
    """
    Manages a flock of birds using classic Boids rules:
    separation, alignment, cohesion + small wind noise.
    """

    def __init__(self, config):
        b_cfg = config['birds']
        env_cfg = config['environment']

        self.map_width = env_cfg['width']
        self.map_height = env_cfg['height']
        self.max_speed = b_cfg['max_speed']

        self.sep_radius = b_cfg['separation_radius']
        self.align_radius = b_cfg['alignment_radius']
        self.cohesion_radius = b_cfg['cohesion_radius']

        self.sep_weight = b_cfg['separation_weight']
        self.align_weight = b_cfg['alignment_weight']
        self.cohesion_weight = b_cfg['cohesion_weight']
        self.wind_noise_std = b_cfg['wind_noise_std']

        self.count = b_cfg['count']
        self.birds = []

        self._spawn()

    def _spawn(self):
        """Create initial bird positions and velocities."""
        # Spawn in a few flocking groups
        num_groups = max(1, self.count // 10)
        for g in range(num_groups):
            cx = random.uniform(200, self.map_width - 200)
            cy = random.uniform(200, self.map_height - 200)
            group_size = self.count // num_groups
            if g == num_groups - 1:
                group_size = self.count - len(self.birds)

            for _ in range(group_size):
                x = cx + random.gauss(0, 50)
                y = cy + random.gauss(0, 50)
                angle = random.uniform(0, 2 * math.pi)
                speed = random.uniform(0.5, self.max_speed)
                vx = speed * math.cos(angle)
                vy = speed * math.sin(angle)
                self.birds.append(Bird(x, y, vx, vy))

    def update(self, dt=1.0):
        """Update all birds using boids rules."""
        n = len(self.birds)
        if n == 0:
            return

        for i in range(n):
            bi = self.birds[i]
            sep_x, sep_y = 0.0, 0.0
            align_x, align_y = 0.0, 0.0
            coh_x, coh_y = 0.0, 0.0
            sep_count = 0
            align_count = 0
            coh_count = 0

            for j in range(n):
                if i == j:
                    continue
                bj = self.birds[j]
                dx = bj.x - bi.x
                dy = bj.y - bi.y
                dist = math.sqrt(dx * dx + dy * dy)

                if dist < self.sep_radius and dist > 0:
                    sep_x -= dx / dist
                    sep_y -= dy / dist
                    sep_count += 1

                if dist < self.align_radius:
                    align_x += bj.vx
                    align_y += bj.vy
                    align_count += 1

                if dist < self.cohesion_radius:
                    coh_x += bj.x
                    coh_y += bj.y
                    coh_count += 1

            # Average and apply weights
            ax, ay = 0.0, 0.0

            if sep_count > 0:
                ax += self.sep_weight * sep_x / sep_count
                ay += self.sep_weight * sep_y / sep_count

            if align_count > 0:
                avg_vx = align_x / align_count
                avg_vy = align_y / align_count
                ax += self.align_weight * (avg_vx - bi.vx) * 0.1
                ay += self.align_weight * (avg_vy - bi.vy) * 0.1

            if coh_count > 0:
                center_x = coh_x / coh_count
                center_y = coh_y / coh_count
                ax += self.cohesion_weight * (center_x - bi.x) * 0.005
                ay += self.cohesion_weight * (center_y - bi.y) * 0.005

            # Wind noise
            ax += random.gauss(0, self.wind_noise_std)
            ay += random.gauss(0, self.wind_noise_std)

            bi.vx += ax * dt
            bi.vy += ay * dt

            # Clamp speed
            speed = math.sqrt(bi.vx ** 2 + bi.vy ** 2)
            if speed > self.max_speed:
                bi.vx = bi.vx / speed * self.max_speed
                bi.vy = bi.vy / speed * self.max_speed

            # Update position
            bi.x += bi.vx * dt
            bi.y += bi.vy * dt

            # Wrap around map edges
            if bi.x < 0:
                bi.x += self.map_width
            elif bi.x > self.map_width:
                bi.x -= self.map_width
            if bi.y < 0:
                bi.y += self.map_height
            elif bi.y > self.map_height:
                bi.y -= self.map_height

    def get_birds(self):
        """Return list of bird dicts for other modules."""
        return [{'x': b.x, 'y': b.y, 'vx': b.vx, 'vy': b.vy} for b in self.birds]

    def predict_position(self, bird_dict, dt):
        """Predict future position of a bird."""
        return (bird_dict['x'] + bird_dict['vx'] * dt,
                bird_dict['y'] + bird_dict['vy'] * dt)
