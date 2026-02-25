"""
Spatial Hashing for fast neighbor queries.
Divides the 2D map into a uniform grid of cells.
Objects are stored in their cell; neighbor queries only check adjacent cells.
"""

import math


class SpatialHash:
    """Grid-based spatial index for O(1) average neighbor lookups."""

    def __init__(self, width, height, cell_size):
        self.width = width
        self.height = height
        self.cell_size = cell_size
        self.cols = math.ceil(width / cell_size)
        self.rows = math.ceil(height / cell_size)
        self.cells = {}  # (col, row) -> list of (obj_id, x, y, radius)

    def clear(self):
        """Remove all objects from the hash."""
        self.cells.clear()

    def _key(self, x, y):
        """Return the cell key for a given world position."""
        col = max(0, min(int(x / self.cell_size), self.cols - 1))
        row = max(0, min(int(y / self.cell_size), self.rows - 1))
        return (col, row)

    def insert(self, obj_id, x, y, radius=0.0):
        """Insert an object into the spatial hash."""
        # Object may span multiple cells if it has a non-zero radius
        min_col = max(0, int((x - radius) / self.cell_size))
        max_col = min(self.cols - 1, int((x + radius) / self.cell_size))
        min_row = max(0, int((y - radius) / self.cell_size))
        max_row = min(self.rows - 1, int((y + radius) / self.cell_size))

        entry = (obj_id, x, y, radius)
        for c in range(min_col, max_col + 1):
            for r in range(min_row, max_row + 1):
                key = (c, r)
                if key not in self.cells:
                    self.cells[key] = []
                self.cells[key].append(entry)

    def query_radius(self, x, y, query_radius):
        """
        Return all objects within query_radius of (x, y).
        Returns list of (obj_id, ox, oy, obj_radius, distance).
        """
        results = []
        seen = set()
        min_col = max(0, int((x - query_radius) / self.cell_size))
        max_col = min(self.cols - 1, int((x + query_radius) / self.cell_size))
        min_row = max(0, int((y - query_radius) / self.cell_size))
        max_row = min(self.rows - 1, int((y + query_radius) / self.cell_size))

        qr_sq = query_radius * query_radius
        for c in range(min_col, max_col + 1):
            for r in range(min_row, max_row + 1):
                bucket = self.cells.get((c, r))
                if bucket is None:
                    continue
                for obj_id, ox, oy, obj_radius in bucket:
                    if obj_id in seen:
                        continue
                    dx = ox - x
                    dy = oy - y
                    dist_sq = dx * dx + dy * dy
                    if dist_sq <= qr_sq:
                        seen.add(obj_id)
                        results.append((obj_id, ox, oy, obj_radius, math.sqrt(dist_sq)))

        return results

    def query_point(self, x, y):
        """Return all objects in the same cell as (x, y)."""
        key = self._key(x, y)
        return self.cells.get(key, [])
