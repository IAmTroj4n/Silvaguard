"""
Pygame Renderer – Real-time 2D visualization of the SilvaGuard simulation.
Renders forest, fire heatmap, drones with FOV cones, birds, and alerts.
"""

import os
import math
import pygame


class Renderer:
    """Pygame-based visualization for the SilvaGuard simulation."""

    def __init__(self, config):
        vis_cfg = config['visualization']
        env_cfg = config['environment']
        drone_cfg = config['drones']

        self.win_w = vis_cfg['window_width']
        self.win_h = vis_cfg['window_height']
        self.fps = vis_cfg['fps']
        self.show_fov = vis_cfg['show_fov']
        self.show_collision = vis_cfg['show_collision_boundaries']

        self.map_w = env_cfg['width']
        self.map_h = env_cfg['height']

        # Scale factors
        self.scale_x = self.win_w / self.map_w
        self.scale_y = self.win_h / self.map_h

        # Colors
        self.bg_color = tuple(vis_cfg['background_color'])
        self.tree_color = tuple(vis_cfg['tree_color'])
        self.fire_hot = tuple(vis_cfg['fire_color_hot'])
        self.fire_cool = tuple(vis_cfg['fire_color_cool'])
        self.drone_color = tuple(vis_cfg['drone_color'])
        self.fov_color = tuple(vis_cfg['fov_color'][:3])
        self.fov_alpha = vis_cfg['fov_color'][3] if len(vis_cfg['fov_color']) > 3 else 40
        self.bird_color = tuple(vis_cfg['bird_color'])
        self.alert_color = tuple(vis_cfg['alert_color'])
        self.smoke_color = tuple(vis_cfg['smoke_color'][:3])

        # Initialize Pygame
        pygame.init()
        self.screen = pygame.display.set_mode((self.win_w, self.win_h))
        pygame.display.set_caption("SilvaGuard – Forest Risk Monitoring")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('consolas', 13)
        self.font_large = pygame.font.SysFont('consolas', 16, bold=True)

        # Semi-transparent surfaces for overlays
        self._fov_surface = pygame.Surface((self.win_w, self.win_h), pygame.SRCALPHA)
        self._fire_surface = pygame.Surface((self.win_w, self.win_h), pygame.SRCALPHA)

        # Load drone image
        self.drone_image = None
        image_path = drone_cfg.get('image_path', '')
        if image_path:
            # Resolve relative to project root
            abs_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), image_path)
            if os.path.exists(abs_path):
                raw = pygame.image.load(abs_path).convert_alpha()
                # Scale to a nice size (about 28x28 pixels on screen)
                self.drone_image = pygame.transform.smoothscale(raw, (56, 56))
                print(f"  Loaded drone image: {abs_path}")
            else:
                print(f"  WARNING: Drone image not found at {abs_path}")


    def _to_screen(self, x, y):
        """Convert world coords to screen pixel coords."""
        return int(x * self.scale_x), int(y * self.scale_y)

    def _scale_radius(self, r):
        """Scale a world radius to screen pixels."""
        return max(1, int(r * self.scale_x))

    def render(self, forest_map, fire_grid, drones, bird_flock, hq, metrics, frame_num):
        """
        Render one frame of the simulation.

        Returns:
            False if user closed window, True otherwise.
        """
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return False

        self.screen.fill(self.bg_color)

        # 1) Draw fire heatmap
        self._draw_fire(fire_grid)

        # 2) Draw trees
        self._draw_trees(forest_map)

        # 3) Draw birds
        self._draw_birds(bird_flock)

        # 4) Draw drones with FOV
        self._draw_drones(drones)

        # 5) Draw active alerts
        self._draw_alerts(hq)

        # 6) Draw HUD
        self._draw_hud(frame_num, drones, fire_grid, hq, metrics)

        pygame.display.flip()
        self.clock.tick(self.fps)

        return True

    def _draw_trees(self, forest_map):
        """Draw all trees as green circles."""
        for tree in forest_map.trees:
            sx, sy = self._to_screen(tree.x, tree.y)
            sr = self._scale_radius(tree.radius)
            pygame.draw.circle(self.screen, self.tree_color, (sx, sy), sr)

    def _draw_fire(self, fire_grid):
        """Draw fire heatmap overlay."""
        self._fire_surface.fill((0, 0, 0, 0))
        cell_w = int(fire_grid.cell_size * self.scale_x)
        cell_h = int(fire_grid.cell_size * self.scale_y)

        for r in range(fire_grid.rows):
            for c in range(fire_grid.cols):
                temp = fire_grid.temperature[r, c]
                smoke = fire_grid.smoke[r, c]

                if temp > 1 or smoke > 0.01:
                    sx = int(c * fire_grid.cell_size * self.scale_x)
                    sy = int(r * fire_grid.cell_size * self.scale_y)

                    if temp > 1:
                        t_norm = min(1.0, temp / fire_grid.max_temp)
                        fr = int(self.fire_cool[0] + (self.fire_hot[0] - self.fire_cool[0]) * t_norm)
                        fg = int(self.fire_cool[1] + (self.fire_hot[1] - self.fire_cool[1]) * t_norm)
                        fb = int(self.fire_cool[2] + (self.fire_hot[2] - self.fire_cool[2]) * t_norm)
                        alpha = int(80 + 170 * t_norm)
                        pygame.draw.rect(self._fire_surface, (fr, fg, fb, alpha),
                                         (sx, sy, cell_w + 1, cell_h + 1))
                    elif smoke > 0.01:
                        alpha = int(30 + 70 * smoke)
                        pygame.draw.rect(self._fire_surface,
                                         (*self.smoke_color, alpha),
                                         (sx, sy, cell_w + 1, cell_h + 1))

        self.screen.blit(self._fire_surface, (0, 0))

    def _draw_birds(self, bird_flock):
        """Draw bird flock as small triangles."""
        for bird in bird_flock.birds:
            sx, sy = self._to_screen(bird.x, bird.y)
            # Draw as small triangle pointing in movement direction
            angle = math.atan2(bird.vy, bird.vx)
            size = 3
            pts = [
                (sx + int(size * math.cos(angle)),
                 sy + int(size * math.sin(angle))),
                (sx + int(size * 0.6 * math.cos(angle + 2.4)),
                 sy + int(size * 0.6 * math.sin(angle + 2.4))),
                (sx + int(size * 0.6 * math.cos(angle - 2.4)),
                 sy + int(size * 0.6 * math.sin(angle - 2.4))),
            ]
            pygame.draw.polygon(self.screen, self.bird_color, pts)

    def _draw_drones(self, drones):
        """Draw drones using the custom image and their FOV cones."""
        self._fov_surface.fill((0, 0, 0, 0))

        for drone in drones:
            sx, sy = self._to_screen(drone.x, drone.y)

            # FOV cone
            if self.show_fov:
                radar_px = int(drone.radar_radius * self.scale_x)
                half_fov = drone.fov_angle / 2.0
                heading = drone.heading

                # Draw arc as filled polygon
                num_segments = 20
                points = [(sx, sy)]
                for i in range(num_segments + 1):
                    a = heading - half_fov + (drone.fov_angle * i / num_segments)
                    px = sx + int(radar_px * math.cos(a))
                    py = sy + int(radar_px * math.sin(a))
                    points.append((px, py))
                points.append((sx, sy))

                if len(points) >= 3:
                    pygame.draw.polygon(self._fov_surface,
                                        (*self.fov_color, self.fov_alpha), points)

            # Drone body — use image if available, fall back to circle
            if self.drone_image is not None:
                # Fixed orientation — no rotation
                rect = self.drone_image.get_rect(center=(sx, sy))
                self.screen.blit(self.drone_image, rect)
            else:
                pygame.draw.circle(self.screen, self.drone_color, (sx, sy), 5)
                pygame.draw.circle(self.screen, (255, 255, 255), (sx, sy), 5, 1)
                hx = sx + int(8 * math.cos(drone.heading))
                hy = sy + int(8 * math.sin(drone.heading))
                pygame.draw.line(self.screen, (255, 255, 255), (sx, sy), (hx, hy), 2)

            # Battery bar
            bar_w = 24
            bar_h = 4
            bx = sx - bar_w // 2
            by = sy - 20
            fill = max(0, drone.battery / 100.0)
            color = (0, 200, 0) if fill > 0.5 else (255, 200, 0) if fill > 0.2 else (255, 0, 0)
            pygame.draw.rect(self.screen, (60, 60, 60), (bx, by, bar_w, bar_h))
            pygame.draw.rect(self.screen, color, (bx, by, int(bar_w * fill), bar_h))

        self.screen.blit(self._fov_surface, (0, 0))

    def _draw_alerts(self, hq):
        """Draw flashing markers at alert locations."""
        recent = hq.get_recent_alerts(10)
        for alert in recent:
            coords = alert['coordinates']
            sx, sy = self._to_screen(coords['x'], coords['y'])

            # Pulsing ring
            pulse = abs(math.sin(pygame.time.get_ticks() * 0.005)) * 8 + 8
            pygame.draw.circle(self.screen, self.alert_color, (sx, sy), int(pulse), 2)

            # Label
            label = self.font.render(alert['event_type'].upper(), True, self.alert_color)
            self.screen.blit(label, (sx + 12, sy - 8))

    def _draw_hud(self, frame_num, drones, fire_grid, hq, metrics):
        """Draw heads-up display with stats."""
        lines = [
            f"SILVAGUARD  |  Frame: {frame_num}",
            f"Drones: {len(drones)}  |  Fire cells: {fire_grid.active_cells}",
            f"Alerts: {hq.alert_count}  |  Rejected: {hq.rejected_count}",
            f"Collisions: {metrics.total_collisions}",
            f"Avg CPU: {metrics.avg_cpu_time:.1f} ms/frame",
            f"FPS: {self.clock.get_fps():.0f}",
        ]

        # Semi-transparent background
        hud_h = len(lines) * 17 + 10
        hud_surface = pygame.Surface((240, hud_h), pygame.SRCALPHA)
        hud_surface.fill((0, 0, 0, 160))
        self.screen.blit(hud_surface, (5, 5))

        for i, line in enumerate(lines):
            color = (200, 230, 200) if i > 0 else (100, 255, 100)
            txt = (self.font_large if i == 0 else self.font).render(line, True, color)
            self.screen.blit(txt, (10, 10 + i * 17))

    def close(self):
        """Shut down Pygame."""
        pygame.quit()
