"""
Collision Avoidance – Three-layer avoidance system.
A) Tree repulsive potential field + hard push-out
B) ORCA-inspired drone-to-drone avoidance
C) Predictive bird avoidance
Uses SpatialHash for efficient neighbor queries.
"""

import math


class CollisionAvoidance:
    """Layered collision avoidance for drones."""

    DRONE_RADIUS = 5.0          # Physical radius of a drone
    HARD_PUSHOUT_MARGIN = 8.0   # Extra clearance beyond tree radius

    def __init__(self, config):
        c_cfg = config['collision']
        self.tree_k = c_cfg['tree_repulsion_k']
        self.tree_min_dist = c_cfg['tree_repulsion_min_dist']
        self.drone_avoid_radius = c_cfg['drone_avoidance_radius']
        self.drone_avoid_strength = c_cfg['drone_avoidance_strength']
        self.bird_avoid_radius = c_cfg['bird_avoidance_radius']
        self.bird_predict_dt = c_cfg['bird_predict_dt']

    def compute_avoidance(self, drone, all_drones, forest_map, bird_list, dt=1.0):
        """
        Compute adjusted velocity for a drone considering all three layers.
        """
        # Start with preferred velocity
        pref_vx, pref_vy = drone.compute_preferred_velocity()

        # Accumulate avoidance forces
        avoid_x, avoid_y = 0.0, 0.0

        # --- A) Tree repulsive force (strong, multi-layered) ---
        tree_force_x, tree_force_y, tree_density = self._tree_avoidance(drone, forest_map)
        avoid_x += tree_force_x
        avoid_y += tree_force_y

        # If deep inside a cluster, override preferred velocity to escape
        if tree_density > 3:
            # Suppress preferred velocity – let avoidance forces dominate
            force_mag = math.sqrt(avoid_x ** 2 + avoid_y ** 2)
            if force_mag > 0.1:
                pref_vx = 0.0
                pref_vy = 0.0
            # Also pick a new waypoint away from here
            drone._target = drone._random_waypoint()

        # --- B) Drone-to-drone ORCA-style ---
        drone_vx, drone_vy = self._drone_avoidance(drone, all_drones)
        avoid_x += drone_vx
        avoid_y += drone_vy

        # --- C) Predictive bird avoidance ---
        bird_vx, bird_vy = self._bird_avoidance(drone, bird_list, dt)
        avoid_x += bird_vx
        avoid_y += bird_vy

        # Combine: preferred + avoidance
        final_vx = pref_vx + avoid_x
        final_vy = pref_vy + avoid_y

        return final_vx, final_vy

    def _tree_avoidance(self, drone, forest_map):
        """
        Repulsive force away from nearby trees with exponential ramp-up.
        Returns (fx, fy, count_of_close_trees) so the caller can detect
        when the drone is deep inside a cluster.
        """
        fx, fy = 0.0, 0.0
        close_count = 0
        # Query a wide area so we start steering early
        query_r = self.tree_min_dist * 5
        nearby = forest_map.get_trees_near(drone.x, drone.y, query_r)

        for tree, dist in nearby:
            effective_dist = max(0.5, dist - tree.radius - self.DRONE_RADIUS)

            if effective_dist < self.tree_min_dist:
                close_count += 1
                # Direction away from tree
                dx = drone.x - tree.x
                dy = drone.y - tree.y
                d = math.sqrt(dx * dx + dy * dy)
                if d < 0.01:
                    dx, dy, d = 1.0, 0.0, 1.0

                # Exponentially stronger the closer we get
                if effective_dist < 3.0:
                    # Inside or nearly touching — very strong push
                    force_mag = self.tree_k * 4.0 / max(0.25, effective_dist ** 2)
                elif effective_dist < 8.0:
                    force_mag = self.tree_k * 2.0 / (effective_dist ** 2)
                else:
                    force_mag = self.tree_k / (effective_dist ** 2)

                fx += (dx / d) * force_mag
                fy += (dy / d) * force_mag

            elif effective_dist < self.tree_min_dist * 2.5:
                # Gentle outer repulsion to steer around clusters early
                dx = drone.x - tree.x
                dy = drone.y - tree.y
                d = math.sqrt(dx * dx + dy * dy)
                if d > 0.01:
                    gentle_force = self.tree_k * 0.1 / (effective_dist ** 2)
                    fx += (dx / d) * gentle_force
                    fy += (dy / d) * gentle_force

        return fx, fy, close_count

    def hard_push_out(self, drone, forest_map):
        """
        Hard resolution: if the drone is overlapping any tree after movement,
        push it out along the penetration normal. Call this AFTER apply_velocity.
        Returns True if a push-out occurred.
        """
        pushed = False
        clearance = self.DRONE_RADIUS + self.HARD_PUSHOUT_MARGIN
        nearby = forest_map.get_trees_near(drone.x, drone.y, clearance + 15)

        for tree, dist in nearby:
            min_allowed = tree.radius + clearance
            if dist < min_allowed and dist > 0.01:
                # Push out along the line from tree center to drone
                dx = drone.x - tree.x
                dy = drone.y - tree.y
                d = math.sqrt(dx * dx + dy * dy)
                if d < 0.01:
                    dx, dy, d = 1.0, 0.0, 1.0

                push_dist = min_allowed - dist + 1.0  # +1 extra margin
                drone.x += (dx / d) * push_dist
                drone.y += (dy / d) * push_dist
                pushed = True

        # Re-clamp to map bounds
        drone.x = max(5, min(drone.map_width - 5, drone.x))
        drone.y = max(5, min(drone.map_height - 5, drone.y))
        return pushed

    def _drone_avoidance(self, drone, all_drones):
        """
        ORCA-inspired: for each nearby drone, compute a velocity adjustment
        that steers away from the velocity obstacle.
        """
        fx, fy = 0.0, 0.0

        for other in all_drones:
            if other.drone_id == drone.drone_id:
                continue

            dx = other.x - drone.x
            dy = other.y - drone.y
            dist = math.sqrt(dx * dx + dy * dy)

            if dist < self.drone_avoid_radius and dist > 0.01:
                # Relative velocity
                rel_vx = drone.vx - other.vx
                rel_vy = drone.vy - other.vy

                # Direction away
                nx = -dx / dist
                ny = -dy / dist

                # Strength increases as distance decreases
                overlap = 1.0 - (dist / self.drone_avoid_radius)
                strength = self.drone_avoid_strength * overlap

                # Project relative velocity onto normal, add correction
                dot = rel_vx * nx + rel_vy * ny
                correction = strength - dot

                if correction > 0:
                    fx += nx * correction * 0.5
                    fy += ny * correction * 0.5

        return fx, fy

    def _bird_avoidance(self, drone, bird_list, dt):
        """Predict future bird positions and steer away."""
        fx, fy = 0.0, 0.0

        for bird in bird_list:
            pred_x = bird['x'] + bird['vx'] * self.bird_predict_dt
            pred_y = bird['y'] + bird['vy'] * self.bird_predict_dt

            dx = pred_x - drone.x
            dy = pred_y - drone.y
            dist = math.sqrt(dx * dx + dy * dy)

            if dist < self.bird_avoid_radius and dist > 0.01:
                avoid_strength = 1.0 - (dist / self.bird_avoid_radius)
                fx -= (dx / dist) * avoid_strength * 1.5
                fy -= (dy / dist) * avoid_strength * 1.5

        return fx, fy

    def check_collision_with_trees(self, drone, forest_map, drone_radius=3.0):
        """Post-move check: did the drone collide with a tree?"""
        collided, tree, dist = forest_map.check_collision(drone.x, drone.y, drone_radius)
        return collided
