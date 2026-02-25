"""
Forest Map – generates tree clusters and provides spatial queries.
"""

import random
import math
from .spatial_hash import SpatialHash


class Tree:
    """A single tree in the forest."""
    __slots__ = ('x', 'y', 'radius', 'height', 'tree_id')

    def __init__(self, tree_id, x, y, radius, height=10.0):
        self.tree_id = tree_id
        self.x = x
        self.y = y
        self.radius = radius
        self.height = height


class ForestMap:
    """
    Generates and stores the forest environment.
    - 20 cluster centres (configurable)
    - Each cluster has 50–200 trees with Gaussian placement
    - Provides a SpatialHash for fast tree collision queries
    """

    # Keep this corridor clear of trees so drones can patrol freely
    EDGE_CLEAR_MARGIN = 120

    def __init__(self, config):
        env_cfg = config['environment']
        self.width = env_cfg['width']
        self.height = env_cfg['height']
        cell_size = env_cfg['spatial_hash_cell_size']

        cluster_cfg = env_cfg['clusters']
        self.num_clusters = cluster_cfg['count']
        self.min_trees = cluster_cfg['min_trees']
        self.max_trees = cluster_cfg['max_trees']
        self.spread_std = cluster_cfg['spread_std']
        self.tree_min_r = cluster_cfg['tree_min_radius']
        self.tree_max_r = cluster_cfg['tree_max_radius']

        self.trees = []          # list of Tree
        self.tree_hash = SpatialHash(self.width, self.height, cell_size)

        self._generate()

    def _in_clear_zone(self, x, y):
        """Check if a point is in the edge corridor that must stay clear."""
        m = self.EDGE_CLEAR_MARGIN
        return x < m or x > self.width - m or y < m or y > self.height - m

    def _generate(self):
        """Create all tree clusters, keeping edge corridors clear."""
        tree_id = 0
        m = self.EDGE_CLEAR_MARGIN + 80  # Cluster centers pushed further in

        for _ in range(self.num_clusters):
            # Place cluster centers well inside the map
            cx = random.uniform(m, self.width - m)
            cy = random.uniform(m, self.height - m)
            n_trees = random.randint(self.min_trees, self.max_trees)

            for _ in range(n_trees):
                tx = random.gauss(cx, self.spread_std)
                ty = random.gauss(cy, self.spread_std)

                # Reject trees that fall in the edge clear zone
                if self._in_clear_zone(tx, ty):
                    continue

                # Clamp to map bounds (inside the clear zone)
                tx = max(self.EDGE_CLEAR_MARGIN, min(self.width - self.EDGE_CLEAR_MARGIN, tx))
                ty = max(self.EDGE_CLEAR_MARGIN, min(self.height - self.EDGE_CLEAR_MARGIN, ty))

                radius = random.uniform(self.tree_min_r, self.tree_max_r)
                height = random.uniform(8, 20)

                tree = Tree(tree_id, tx, ty, radius, height)
                self.trees.append(tree)
                self.tree_hash.insert(tree_id, tx, ty, radius)
                tree_id += 1

    def find_safe_spawn(self):
        """
        Find a random spawn position in the clear edge corridor.
        Guaranteed to have no trees nearby.
        """
        m = self.EDGE_CLEAR_MARGIN
        # Pick a random spot along the perimeter corridor
        side = random.choice(['top', 'bottom', 'left', 'right'])
        if side == 'top':
            return (random.uniform(50, self.width - 50), random.uniform(20, m - 20))
        elif side == 'bottom':
            return (random.uniform(50, self.width - 50), random.uniform(self.height - m + 20, self.height - 20))
        elif side == 'left':
            return (random.uniform(20, m - 20), random.uniform(50, self.height - 50))
        else:
            return (random.uniform(self.width - m + 20, self.width - 20), random.uniform(50, self.height - 50))

    def get_trees_near(self, x, y, query_radius):
        """Return list of (tree, distance) near a point."""
        results = self.tree_hash.query_radius(x, y, query_radius)
        out = []
        for obj_id, ox, oy, obj_radius, dist in results:
            out.append((self.trees[obj_id], dist))
        return out

    def check_collision(self, x, y, obj_radius=1.0):
        """
        Check if a circle at (x,y) with obj_radius collides with any tree.
        Returns (collided: bool, nearest_tree, distance).
        """
        nearby = self.tree_hash.query_radius(x, y, obj_radius + self.tree_max_r + 5)
        nearest_tree = None
        nearest_dist = float('inf')

        for obj_id, ox, oy, tree_radius, dist in nearby:
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_tree = self.trees[obj_id]
            if dist < (tree_radius + obj_radius):
                return True, self.trees[obj_id], dist

        return False, nearest_tree, nearest_dist

    @property
    def tree_count(self):
        return len(self.trees)
