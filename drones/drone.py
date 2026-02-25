"""
Drone – Edge-intelligent sensing node with patrol behavior.
"""

import math
import random


class Drone:
    """
    A single drone with state, sensors, FOV scanning, and patrol logic.
    """

    def __init__(self, drone_id, config, map_width, map_height):
        d_cfg = config['drones']

        self.drone_id = drone_id
        self.map_width = map_width
        self.map_height = map_height

        # State – start in a clear area near the edge
        self.x = 50.0
        self.y = 50.0
        self.vx = 0.0
        self.vy = 0.0
        self.heading = random.uniform(0, 2 * math.pi)
        self.max_speed = d_cfg['max_speed']
        self.battery = d_cfg['initial_battery']
        self.battery_drain = d_cfg['battery_drain_rate']

        # Sensors
        self.radar_radius = d_cfg['radar_radius']
        self.fov_angle = math.radians(d_cfg['fov_angle'])

        # Patrol – systematic circuit route covering the map
        self.waypoint_radius = d_cfg['patrol_waypoint_radius']
        self._waypoints = self._build_patrol_route()
        self._wp_index = 0
        self._target = self._waypoints[0]

        # Alert cooldown (avoid spamming)
        self._alert_cooldown = 0

        # Investigation mode – circle around fire when detected
        self._investigating = False
        self._invest_waypoints = []
        self._invest_wp_index = 0
        self._invest_orbit_radius = 120.0  # Safe distance from fire center
        self._invest_orbit_points = 12     # Waypoints around the circle
        self._saved_wp_index = 0           # To resume patrol after investigation

    def _build_patrol_route(self):
        """
        Build a serpentine patrol route that covers the entire map.
        The drone zigzags across the map in horizontal strips,
        then returns along the perimeter.
        """
        margin = 80  # Stay this far from map edges
        spacing = 300  # Distance between patrol strips (well within radar range)
        route = []

        # Serpentine across the map
        y = margin
        going_right = True
        while y < self.map_height - margin:
            if going_right:
                route.append((margin, y))
                route.append((self.map_width - margin, y))
            else:
                route.append((self.map_width - margin, y))
                route.append((margin, y))
            going_right = not going_right
            y += spacing

        # Close the loop back to start
        route.append((margin, margin))

        return route

    def start_investigation(self, fire_x, fire_y):
        """
        Switch to investigation mode: orbit around the fire location.
        The drone will circle the fire at a safe distance, then
        resume its normal patrol.
        """
        if self._investigating:
            return  # Already investigating, don't reset

        self._investigating = True
        self._saved_wp_index = self._wp_index
        self._invest_waypoints = []
        self._invest_wp_index = 0

        # Generate circular orbit waypoints around fire
        for i in range(self._invest_orbit_points):
            angle = 2 * math.pi * i / self._invest_orbit_points
            wx = fire_x + self._invest_orbit_radius * math.cos(angle)
            wy = fire_y + self._invest_orbit_radius * math.sin(angle)
            # Clamp to map
            wx = max(50, min(self.map_width - 50, wx))
            wy = max(50, min(self.map_height - 50, wy))
            self._invest_waypoints.append((wx, wy))

        # Start from the closest waypoint
        best_i = 0
        best_dist = float('inf')
        for i, (wx, wy) in enumerate(self._invest_waypoints):
            d = math.sqrt((wx - self.x) ** 2 + (wy - self.y) ** 2)
            if d < best_dist:
                best_dist = d
                best_i = i
        self._invest_wp_index = best_i
        self._target = self._invest_waypoints[best_i]

    def _random_waypoint(self):
        """Pick a random patrol target within map bounds (fallback)."""
        return (random.uniform(80, self.map_width - 80),
                random.uniform(80, self.map_height - 80))

    def _desired_velocity(self):
        """Compute desired velocity toward current waypoint."""
        dx = self._target[0] - self.x
        dy = self._target[1] - self.y
        dist = math.sqrt(dx * dx + dy * dy)

        if dist < self.waypoint_radius:
            if self._investigating:
                # Advance through orbit waypoints
                self._invest_wp_index += 1
                if self._invest_wp_index >= len(self._invest_waypoints):
                    # Investigation orbit complete – resume normal patrol
                    self._investigating = False
                    self._wp_index = self._saved_wp_index
                    self._target = self._waypoints[self._wp_index]
                else:
                    self._target = self._invest_waypoints[self._invest_wp_index]
            else:
                # Normal patrol: advance to next waypoint
                self._wp_index = (self._wp_index + 1) % len(self._waypoints)
                self._target = self._waypoints[self._wp_index]

            dx = self._target[0] - self.x
            dy = self._target[1] - self.y
            dist = math.sqrt(dx * dx + dy * dy)

        # Move slightly faster during investigation
        speed = self.max_speed * (1.2 if self._investigating else 1.0)
        if dist > 0:
            return (dx / dist * speed, dy / dist * speed)
        return (0.0, 0.0)

    def compute_preferred_velocity(self):
        """Return the velocity the drone would like to travel at (before avoidance)."""
        return self._desired_velocity()

    def apply_velocity(self, vx, vy, dt=1.0):
        """
        Apply a (possibly modified) velocity and update position.
        Called after collision avoidance adjusts the velocity.
        """
        speed = math.sqrt(vx * vx + vy * vy)
        if speed > self.max_speed:
            vx = vx / speed * self.max_speed
            vy = vy / speed * self.max_speed

        self.vx = vx
        self.vy = vy
        self.x += vx * dt
        self.y += vy * dt

        # Clamp to map
        self.x = max(5, min(self.map_width - 5, self.x))
        self.y = max(5, min(self.map_height - 5, self.y))

        # Update heading
        if speed > 0.1:
            self.heading = math.atan2(vy, vx)

        # Drain battery
        self.battery = max(0, self.battery - self.battery_drain * dt)

        # Cooldown
        if self._alert_cooldown > 0:
            self._alert_cooldown -= 1

    def is_in_fov(self, px, py):
        """Check if point (px, py) is within this drone's FOV cone."""
        dx = px - self.x
        dy = py - self.y
        dist = math.sqrt(dx * dx + dy * dy)
        if dist > self.radar_radius or dist < 1e-6:
            return False

        angle_to_point = math.atan2(dy, dx)
        angle_diff = abs(self._angle_diff(angle_to_point, self.heading))
        return angle_diff <= self.fov_angle / 2.0

    def can_alert(self):
        """Check if drone can send an alert (not in cooldown)."""
        return self._alert_cooldown <= 0

    def set_alert_cooldown(self, frames=30):
        """Set cooldown after sending an alert."""
        self._alert_cooldown = frames

    def _angle_diff(self, a, b):
        """Signed shortest angle difference."""
        d = a - b
        while d > math.pi:
            d -= 2 * math.pi
        while d < -math.pi:
            d += 2 * math.pi
        return d

    @property
    def position(self):
        return (self.x, self.y)

    @property
    def velocity(self):
        return (self.vx, self.vy)

    @property
    def speed(self):
        return math.sqrt(self.vx ** 2 + self.vy ** 2)
