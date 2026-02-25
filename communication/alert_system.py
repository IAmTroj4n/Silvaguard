"""
Secure Alert System – HMAC-SHA256 signed alert packets with
simulated transmission (packet loss, latency).
"""

import json
import hmac
import hashlib
import time
import random
import os


class AlertSystem:
    """Generates and transmits signed alert packets."""

    def __init__(self, config):
        comm_cfg = config['communication']
        self.packet_loss_prob = comm_cfg['packet_loss_probability']
        self.min_latency = comm_cfg['min_latency']
        self.max_latency = comm_cfg['max_latency']
        self.secret_key = comm_cfg['secret_key'].encode('utf-8')

        self._packet_counter = 0

    def create_alert(self, drone_id, x, y, event_type, risk_score,
                     temperature, humidity, smoke_density):
        """
        Create a signed alert packet.

        Parameters:
            drone_id: int
            x, y: world coordinates
            event_type: 'fire' or 'intrusion'
            risk_score: float
            temperature, humidity, smoke_density: sensor readings

        Returns:
            dict (the alert packet with signature)
        """
        self._packet_counter += 1

        packet = {
            'device_id': f'DRONE-{drone_id:03d}',
            'timestamp': time.time(),
            'coordinates': {'x': round(x, 2), 'y': round(y, 2)},
            'event_type': event_type,
            'risk_score': round(risk_score, 4),
            'temperature': round(temperature, 2),
            'humidity': round(humidity, 2),
            'smoke_density': round(smoke_density, 4),
            'packet_id': self._packet_counter,
        }

        # Sign the packet
        payload = json.dumps(packet, sort_keys=True).encode('utf-8')
        signature = hmac.new(self.secret_key, payload, hashlib.sha256).hexdigest()
        packet['signature'] = signature

        return packet

    def transmit(self, packet):
        """
        Simulate transmission with packet loss and latency.

        Returns:
            (delivered: bool, latency: float, packet)
        """
        # Simulate packet loss
        if random.random() < self.packet_loss_prob:
            return False, 0.0, packet

        # Simulate latency
        latency = random.uniform(self.min_latency, self.max_latency)

        return True, latency, packet


class HQ:
    """
    Headquarters – receives, verifies, and logs alert packets.
    """

    def __init__(self, config, event_log_path='events.json'):
        comm_cfg = config['communication']
        self.secret_key = comm_cfg['secret_key'].encode('utf-8')
        self.event_log_path = event_log_path

        self.valid_alerts = []
        self.rejected_count = 0
        self.total_received = 0

    def receive(self, packet):
        """
        Verify and process an incoming alert packet.

        Returns:
            (valid: bool, reason: str)
        """
        self.total_received += 1

        # Extract and remove signature
        received_sig = packet.get('signature')
        if not received_sig:
            self.rejected_count += 1
            return False, 'missing_signature'

        # Recompute signature
        verify_packet = {k: v for k, v in packet.items() if k != 'signature'}
        payload = json.dumps(verify_packet, sort_keys=True).encode('utf-8')
        expected_sig = hmac.new(self.secret_key, payload, hashlib.sha256).hexdigest()

        if not hmac.compare_digest(received_sig, expected_sig):
            self.rejected_count += 1
            return False, 'invalid_signature'

        # Valid – log it
        self.valid_alerts.append(packet)
        return True, 'accepted'

    def save_event_log(self):
        """Write all valid alerts to JSON file."""
        with open(self.event_log_path, 'w') as f:
            json.dump(self.valid_alerts, f, indent=2)

    def get_recent_alerts(self, n=5):
        """Return the N most recent valid alerts."""
        return self.valid_alerts[-n:]

    @property
    def alert_count(self):
        return len(self.valid_alerts)
