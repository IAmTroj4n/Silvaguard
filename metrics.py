"""
Metrics Collector – Tracks simulation performance metrics and exports CSV.
"""

import csv
import time


class MetricsCollector:
    """Collects per-frame and aggregate simulation metrics."""

    def __init__(self, config):
        m_cfg = config['metrics']
        self.csv_path = m_cfg['output_csv']

        # Per-frame data
        self.frames = []

        # Aggregates
        self.total_true_positives = 0
        self.total_false_positives = 0
        self.total_collisions = 0
        self.total_packets_sent = 0
        self.total_packets_lost = 0

        self._frame_start = None

    def start_frame(self):
        """Call at the beginning of each frame."""
        self._frame_start = time.perf_counter()

    def end_frame(self, frame_num, avg_risk, fire_active, drone_count,
                  alerts_this_frame=0, collisions_this_frame=0,
                  packets_sent=0, packets_lost=0):
        """
        Call at the end of each frame to record metrics.
        """
        cpu_time = time.perf_counter() - self._frame_start if self._frame_start else 0

        self.total_collisions += collisions_this_frame
        self.total_packets_sent += packets_sent
        self.total_packets_lost += packets_lost

        frame_data = {
            'frame': frame_num,
            'cpu_time_ms': round(cpu_time * 1000, 3),
            'avg_risk_score': round(avg_risk, 4),
            'fire_active': fire_active,
            'drone_count': drone_count,
            'alerts': alerts_this_frame,
            'collisions_frame': collisions_this_frame,
            'total_collisions': self.total_collisions,
            'true_positives': self.total_true_positives,
            'false_positives': self.total_false_positives,
            'packets_sent': self.total_packets_sent,
            'packets_lost': self.total_packets_lost,
            'packet_loss_rate': (
                round(self.total_packets_lost / self.total_packets_sent, 4)
                if self.total_packets_sent > 0 else 0.0
            ),
        }
        self.frames.append(frame_data)

    def record_true_positive(self):
        self.total_true_positives += 1

    def record_false_positive(self):
        self.total_false_positives += 1

    def export_csv(self):
        """Write all frame data to CSV."""
        if not self.frames:
            return

        fieldnames = list(self.frames[0].keys())
        with open(self.csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.frames)

    @property
    def total_frames(self):
        return len(self.frames)

    @property
    def avg_cpu_time(self):
        if not self.frames:
            return 0
        return sum(f['cpu_time_ms'] for f in self.frames) / len(self.frames)
