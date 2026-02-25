"""
SilvaGuard – Main Simulation Entry Point

Loads configuration, creates all modules, and runs the simulation loop:
  1. Update fire spread
  2. Update birds
  3. For each drone: scan, sense, score risk, detect intrusion, avoid collisions, move, alert
  4. Record metrics
  5. Render frame
  6. On exit: export CSV + JSON
"""

import sys
import os
import math
import yaml

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from environment.forest_map import ForestMap
from environment.spatial_hash import SpatialHash
from fire_model.fire_grid import FireGrid
from sensors.sensor_suite import SensorSuite
from sensors.risk_engine import RiskEngine
from drones.drone import Drone
from drones.boids import BoidFlock
from collision.avoidance import CollisionAvoidance
from communication.alert_system import AlertSystem, HQ
from visualization.renderer import Renderer
from metrics import MetricsCollector


def load_config(path='config.yaml'):
    """Load YAML configuration file."""
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    """Run the SilvaGuard simulation."""
    print("=" * 60)
    print("  SILVAGUARD – Forest Risk Monitoring Simulation")
    print("=" * 60)

    # --- Load config ---
    config = load_config()
    env_cfg = config['environment']
    map_w = env_cfg['width']
    map_h = env_cfg['height']

    print(f"  Map: {map_w} x {map_h} units")

    # --- Create modules ---
    print("  Generating forest...")
    forest = ForestMap(config)
    print(f"  Trees placed: {forest.tree_count}")

    print("  Initializing fire model...")
    fire = FireGrid(config)
    fire.set_tree_clusters(forest)  # Fires ignite near tree clusters

    print("  Creating sensors & risk engine...")
    sensors = SensorSuite(config)
    risk_engine = RiskEngine(config)

    print("  Spawning drones...")
    num_drones = config['drones']['count']
    drones = [Drone(i, config, map_w, map_h) for i in range(num_drones)]
    # Place drones in clear edge corridors (no trees)
    for d in drones:
        sx, sy = forest.find_safe_spawn()
        d.x, d.y = sx, sy
    print(f"  Drones active: {num_drones} (spawned in clear zone)")

    print("  Spawning bird flocks...")
    birds = BoidFlock(config)
    print(f"  Birds: {birds.count}")

    print("  Initializing collision avoidance...")
    collision = CollisionAvoidance(config)

    # Resolve initial spawn overlaps with trees
    for d in drones:
        collision.hard_push_out(d, forest)

    print("  Setting up secure communication...")
    alert_system = AlertSystem(config)
    hq = HQ(config, config['metrics']['event_log_json'])

    print("  Setting up metrics...")
    metrics = MetricsCollector(config)

    print("  Starting renderer...")
    renderer = Renderer(config)

    # --- Drone spatial hash (rebuilt each frame) ---
    drone_hash = SpatialHash(map_w, map_h, env_cfg['spatial_hash_cell_size'])

    print("\n  Simulation running! Press ESC or close window to stop.\n")

    # ============================================================
    #  SIMULATION LOOP
    # ============================================================
    frame = 0
    running = True

    while running:
        metrics.start_frame()

        # 1) Update fire spread
        fire.update(dt=1.0)

        # 2) Update birds
        birds.update(dt=1.0)
        bird_list = birds.get_birds()

        # Rebuild drone spatial hash
        drone_hash.clear()
        for d in drones:
            drone_hash.insert(d.drone_id, d.x, d.y, 5.0)

        # Per-frame counters
        frame_alerts = 0
        frame_collisions = 0
        frame_packets_sent = 0
        frame_packets_lost = 0
        risk_sum = 0.0

        # 3) For each drone
        for drone in drones:
            # Skip if battery dead
            if drone.battery <= 0:
                continue

            # a) Get nearby birds for sensor reading
            nearby_birds = []
            for b in bird_list:
                dx = b['x'] - drone.x
                dy = b['y'] - drone.y
                if dx * dx + dy * dy < 10000:  # within 100 units
                    nearby_birds.append(b)

            # b) Read environmental sensors
            sensor_data = sensors.read(fire, drone.x, drone.y, nearby_birds)

            # c) Compute wind speed factor
            wx, wy = fire.get_wind_vector()
            wind_speed = math.sqrt(wx * wx + wy * wy)

            # d) Compute risk score
            risk_score = risk_engine.compute_risk(sensor_data, wind_speed)
            risk_sum += risk_score

            # e) Check for fire
            temp_gradient = fire.get_temperature_gradient(drone.x, drone.y)
            fire_confirmed, persistence = risk_engine.check_fire(
                drone.drone_id, risk_score, temp_gradient
            )

            # f) Check for intrusion
            intrusion = risk_engine.check_intrusion(sensor_data)

            # g) Apply collision avoidance and move
            adj_vx, adj_vy = collision.compute_avoidance(
                drone, drones, forest, bird_list, dt=1.0
            )
            drone.apply_velocity(adj_vx, adj_vy, dt=1.0)

            # h) Hard push-out: resolve any tree penetration
            collision.hard_push_out(drone, forest)

            # i) Post-move collision check (should be rare now)
            if collision.check_collision_with_trees(drone, forest):
                frame_collisions += 1

            # i) Send alert if event detected
            if (fire_confirmed or intrusion) and drone.can_alert():
                event_type = 'fire' if fire_confirmed else 'intrusion'

                # Switch drone to investigation mode – orbit the fire area
                if fire_confirmed:
                    drone.start_investigation(drone.x, drone.y)

                packet = alert_system.create_alert(
                    drone.drone_id, drone.x, drone.y,
                    event_type, risk_score,
                    sensor_data['temperature'],
                    sensor_data['humidity'],
                    sensor_data['smoke_density']
                )

                delivered, latency, _ = alert_system.transmit(packet)
                frame_packets_sent += 1

                if delivered:
                    valid, reason = hq.receive(packet)
                    if valid:
                        frame_alerts += 1
                        # Determine TP/FP
                        actual_fire = sensor_data['raw_fire_temp'] > 50
                        if event_type == 'fire':
                            if actual_fire:
                                metrics.record_true_positive()
                            else:
                                metrics.record_false_positive()

                        print(f"  [{event_type.upper()}] Drone-{drone.drone_id:03d} "
                              f"at ({drone.x:.0f}, {drone.y:.0f}) "
                              f"risk={risk_score:.3f} "
                              f"latency={latency*1000:.1f}ms")
                else:
                    frame_packets_lost += 1

                drone.set_alert_cooldown(30)

        # 4) Record metrics
        avg_risk = risk_sum / max(1, len(drones))
        metrics.end_frame(
            frame, avg_risk, fire.is_fire_active(), len(drones),
            frame_alerts, frame_collisions,
            frame_packets_sent, frame_packets_lost
        )

        # 5) Render
        running = renderer.render(forest, fire, drones, birds, hq, metrics, frame)

        frame += 1

    # ============================================================
    #  CLEANUP
    # ============================================================
    print("\n" + "=" * 60)
    print("  Simulation ended.")
    print(f"  Total frames: {metrics.total_frames}")
    print(f"  Total alerts: {hq.alert_count}")
    print(f"  True positives: {metrics.total_true_positives}")
    print(f"  False positives: {metrics.total_false_positives}")
    print(f"  Total collisions: {metrics.total_collisions}")
    print(f"  Avg CPU time: {metrics.avg_cpu_time:.2f} ms/frame")

    print("\n  Exporting metrics...")
    metrics.export_csv()
    print(f"  -> {config['metrics']['output_csv']}")

    hq.save_event_log()
    print(f"  -> {config['metrics']['event_log_json']}")

    renderer.close()
    print("  Done!")
    print("=" * 60)


if __name__ == '__main__':
    main()
