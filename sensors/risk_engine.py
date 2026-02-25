"""
Risk Engine – Rule-based wildfire and intrusion detection.
Computes weighted risk score and applies decision logic.
"""

import math


class RiskEngine:
    """
    Weighted risk scoring for fire and intrusion detection.
    risk = α·T_norm + β·(1 - H_norm) + γ·Smoke_norm + δ·Vib_norm + ε·Sound_norm + ζ·Wind_factor
    """

    def __init__(self, config):
        w = config['risk']['weights']
        self.alpha = w['alpha']
        self.beta = w['beta']
        self.gamma = w['gamma']
        self.delta = w['delta']
        self.epsilon = w['epsilon']
        self.zeta = w['zeta']

        r = config['risk']
        self.alert_threshold = r['alert_threshold']
        self.persistence_threshold = r['persistence_threshold']
        self.gradient_min = r['gradient_min']

        intr = r['intrusion']
        self.vibration_threshold = intr['vibration_threshold']
        self.sound_threshold = intr['sound_threshold']

        # Normalization ranges
        self.temp_max = 800.0 + 25.0  # max fire temp + ambient
        self.humidity_max = 100.0

        # Per-drone persistence counters: drone_id -> frame count above threshold
        self._persistence = {}

    def compute_risk(self, sensor_data, wind_speed=1.0):
        """
        Compute risk score from sensor readings.

        Parameters:
            sensor_data: dict from SensorSuite.read()
            wind_speed: magnitude of wind (0–1 normalized)

        Returns:
            float risk score in [0, 1]
        """
        t_norm = min(1.0, max(0.0, sensor_data['temperature'] / self.temp_max))
        h_norm = min(1.0, max(0.0, sensor_data['humidity'] / self.humidity_max))
        smoke_norm = min(1.0, max(0.0, sensor_data['smoke_density']))
        vib_norm = min(1.0, max(0.0, sensor_data['vibration']))
        sound_norm = min(1.0, max(0.0, sensor_data['sound']))
        wind_factor = min(1.0, max(0.0, wind_speed))

        risk = (self.alpha * t_norm
                + self.beta * (1.0 - h_norm)
                + self.gamma * smoke_norm
                + self.delta * vib_norm
                + self.epsilon * sound_norm
                + self.zeta * wind_factor)

        return min(1.0, max(0.0, risk))

    def check_fire(self, drone_id, risk_score, temp_gradient):
        """
        Check if fire should be confirmed for a drone.

        Returns:
            (confirmed: bool, persistence_count: int)
        """
        if risk_score > self.alert_threshold:
            self._persistence[drone_id] = self._persistence.get(drone_id, 0) + 1
        else:
            self._persistence[drone_id] = max(0, self._persistence.get(drone_id, 0) - 1)

        count = self._persistence.get(drone_id, 0)
        confirmed = (risk_score > self.alert_threshold
                     and count >= self.persistence_threshold
                     and temp_gradient >= self.gradient_min)

        return confirmed, count

    def check_intrusion(self, sensor_data):
        """
        Check for intrusion event based on vibration and sound thresholds.

        Returns:
            bool
        """
        return (sensor_data['vibration'] > self.vibration_threshold
                and sensor_data['sound'] > self.sound_threshold)

    def reset_persistence(self, drone_id):
        """Reset persistence counter for a drone."""
        self._persistence[drone_id] = 0
