"""
Sensor Suite – Simulated environmental sensors for each drone.
All readings have configurable Gaussian noise added.
"""

import random
import math


class SensorSuite:
    """Simulates temperature, humidity, smoke, vibration, and sound sensors."""

    def __init__(self, config):
        s_cfg = config['sensors']
        self.temp_noise = s_cfg['temperature_noise_std']
        self.humidity_noise = s_cfg['humidity_noise_std']
        self.smoke_noise = s_cfg['smoke_noise_std']
        self.vibration_noise = s_cfg['vibration_noise_std']
        self.sound_noise = s_cfg['sound_noise_std']
        self.base_humidity = s_cfg['base_humidity']
        self.base_vibration = s_cfg['base_vibration']
        self.base_sound = s_cfg['base_sound']

    def read(self, fire_grid, x, y, nearby_birds=None):
        """
        Read all sensors at world position (x, y).

        Parameters:
            fire_grid: FireGrid instance for temperature / smoke data
            x, y: world coordinates of the drone
            nearby_birds: list of birds near the drone (affects vibration/sound)

        Returns:
            dict with sensor readings
        """
        # --- Temperature ---
        raw_temp = fire_grid.get_temperature_at(x, y)
        # Ambient is ~25°C, fire adds to it
        ambient = 25.0
        temperature = ambient + raw_temp + random.gauss(0, self.temp_noise)
        temperature = max(0, temperature)

        # --- Humidity ---
        # Humidity drops near fire
        humidity_drop = min(40, raw_temp / 20.0)
        humidity = self.base_humidity - humidity_drop + random.gauss(0, self.humidity_noise)
        humidity = max(0, min(100, humidity))

        # --- Smoke density ---
        raw_smoke = fire_grid.get_smoke_at(x, y)
        smoke_density = raw_smoke + random.gauss(0, self.smoke_noise)
        smoke_density = max(0, min(1.0, smoke_density))

        # --- Vibration ---
        # Base vibration + extra if birds are nearby (simulating ground/air disturbance)
        bird_vibration = 0.0
        if nearby_birds:
            for b in nearby_birds:
                dx = b['x'] - x
                dy = b['y'] - y
                dist = math.sqrt(dx * dx + dy * dy)
                if dist < 80:
                    bird_vibration += 0.1 / max(1, dist / 20.0)
        vibration = self.base_vibration + bird_vibration + random.gauss(0, self.vibration_noise)
        vibration = max(0, min(1.0, vibration))

        # --- Sound ---
        bird_sound = 0.0
        if nearby_birds:
            bird_sound = min(0.3, len(nearby_birds) * 0.03)
        sound = self.base_sound + bird_sound + random.gauss(0, self.sound_noise)
        sound = max(0, min(1.0, sound))

        return {
            'temperature': temperature,
            'humidity': humidity,
            'smoke_density': smoke_density,
            'vibration': vibration,
            'sound': sound,
            'raw_fire_temp': raw_temp,
        }
