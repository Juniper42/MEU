import csv
import os
import threading
import time
from datetime import datetime
from functools import wraps

import pandas as pd
import torch


class GPUMonitor:
    """Device GPU memory monitor supporting continuous Load integration and stage profiling.

    Matches Sec. 5.1.6 and Sec. 5.4 (Table V):
      - `Load` (GB·s) is the time integral of GPU memory during unlearning.
      - Stage-wise `Load` integrates the same device memory readings over each stage
        interval so stage Loads sum to total Load.
      - `Method Load` subtracts the shared memory floor M_0 integrated over stage duration.
    """

    def __init__(self, sample_interval=0.02, save_file_path=None):
        self.sample_interval = sample_interval
        self.save_file_path = save_file_path
        self.monitoring = False
        self.monitor_thread = None
        self.data = []
        self.start_time = None
        self._lock = threading.Lock()
        self.current_stage = ''
        self._active_stage_start = None
        self.stage_intervals = []

    @staticmethod
    def measure_memory_floor():
        """Measure resident GPU memory floor M_0 in GB (CUDA context + resident graph data)."""
        if not torch.cuda.is_available():
            return 0.0
        torch.cuda.synchronize()
        return torch.cuda.memory_reserved() / (1024 ** 3)

    def _get_gpu_memory_info(self):
        if not torch.cuda.is_available():
            return None, None, None
        allocated = torch.cuda.memory_allocated() / 1024 ** 3
        reserved = torch.cuda.memory_reserved() / 1024 ** 3
        device = torch.cuda.current_device()
        total = torch.cuda.get_device_properties(device).total_memory / 1024 ** 3
        usage_rate = reserved / total * 100 if total > 0 else 0.0
        return allocated, reserved, usage_rate

    def _record_sample(self, stage_override=None):
        current_time = time.time()
        allocated, reserved, usage_rate = self._get_gpu_memory_info()
        with self._lock:
            if self.start_time is None:
                return current_time
            elapsed = current_time - self.start_time
            stage = self.current_stage if stage_override is None else stage_override
            if allocated is not None:
                self.data.append({
                    'timestamp': datetime.fromtimestamp(current_time).strftime('%H:%M:%S.%f')[:-3],
                    'elapsed_time': f"{elapsed:.6f}",
                    'memory_allocated_gb': f"{allocated:.6f}",
                    'memory_reserved_gb': f"{reserved:.6f}",
                    'usage_rate_percent': f"{usage_rate:.4f}",
                    'stage': stage,
                })
        return current_time

    def _monitor_loop(self):
        while self.monitoring:
            self._record_sample()
            time.sleep(self.sample_interval)

    def start_monitoring(self):
        if self.monitoring:
            return
        self.monitoring = True
        self.start_time = time.time()
        self.data = []
        self.current_stage = ''
        self._active_stage_start = None
        self.stage_intervals = []
        self._record_sample()
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()

    def start_stage(self, stage_name):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        now = time.time()
        with self._lock:
            if self.start_time is None:
                self.start_time = now
            self.current_stage = stage_name
            self._active_stage_start = now - self.start_time
        self._record_sample(stage_override=stage_name)

    def end_stage(self, stage_name=None):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._record_sample(stage_override=stage_name if stage_name is not None else self.current_stage)
        now = time.time()
        with self._lock:
            name = stage_name if stage_name is not None else self.current_stage
            if self._active_stage_start is not None and name:
                end_elapsed = now - self.start_time
                self.stage_intervals.append((name, self._active_stage_start, max(end_elapsed, self._active_stage_start)))
            self._active_stage_start = None
            self.current_stage = ''

    def stage_callback(self, event, stage_name):
        """Callback compatible with ETR.unlearn / TCGU.unlearn stage hooks."""
        if event == 'start':
            self.start_stage(stage_name)
        elif event == 'end':
            self.end_stage(stage_name)

    def stop_monitoring(self):
        if not self.monitoring:
            return self.data
        self._record_sample()
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2.0)
        if self.save_file_path and self.data:
            self._save_data()
        return self.data

    def _save_data(self):
        directory = os.path.dirname(self.save_file_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        pd.DataFrame(self.data).to_csv(self.save_file_path, index=False)

    def _sorted_series(self):
        with self._lock:
            records = list(self.data)
        if not records:
            return [], []
        pairs = sorted(
            (float(r['elapsed_time']), float(r['memory_reserved_gb']))
            for r in records
        )
        times = [p[0] for p in pairs]
        mems = [p[1] for p in pairs]
        return times, mems

    @staticmethod
    def _interpolate_memory(times, mems, t_query):
        if not times:
            return 0.0
        if t_query <= times[0]:
            return mems[0]
        if t_query >= times[-1]:
            return mems[-1]
        lo, hi = 0, len(times) - 1
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if times[mid] <= t_query:
                lo = mid
            else:
                hi = mid
        dt = times[hi] - times[lo]
        if dt <= 0:
            return mems[hi]
        alpha = (t_query - times[lo]) / dt
        return mems[lo] + alpha * (mems[hi] - mems[lo])

    @classmethod
    def _integrate_window(cls, times, mems, t_start, t_end):
        """Trapezoidal integral and peak memory over [t_start, t_end]."""
        if t_end <= t_start or not times:
            peak = cls._interpolate_memory(times, mems, t_start) if times else 0.0
            return 0.0, peak
        m_start = cls._interpolate_memory(times, mems, t_start)
        m_end = cls._interpolate_memory(times, mems, t_end)
        pts_t = [t_start]
        pts_m = [m_start]
        for t, m in zip(times, mems):
            if t_start < t < t_end:
                pts_t.append(t)
                pts_m.append(m)
        pts_t.append(t_end)
        pts_m.append(m_end)

        integral = 0.0
        for i in range(len(pts_t) - 1):
            dt = pts_t[i + 1] - pts_t[i]
            integral += 0.5 * (pts_m[i] + pts_m[i + 1]) * dt
        return integral, max(pts_m)

    def get_summary(self):
        if not self.data:
            return {'status': 'No monitoring data'}
        reserved = [float(record['memory_reserved_gb']) for record in self.data]
        usage = [float(record['usage_rate_percent']) for record in self.data]
        return {
            'duration_seconds': float(self.data[-1]['elapsed_time']),
            'sample_count': len(self.data),
            'average_memory_gb': sum(reserved) / len(reserved),
            'peak_memory_gb': max(reserved),
            'average_usage_percent': sum(usage) / len(usage),
            'peak_usage_percent': max(usage),
        }

    def compute_memory_load(self, time_interval=None):
        if not self.data:
            return 0.0
        if time_interval is not None:
            return sum(float(record['memory_reserved_gb']) for record in self.data) * time_interval
        times, mems = self._sorted_series()
        if len(times) == 1:
            return mems[0] * self.sample_interval
        load, _ = self._integrate_window(times, mems, times[0], times[-1])
        return load

    def get_stage_profiles(self, floor_gb=0.0):
        """Compute Table V per-stage metrics from the recorded device memory readings.

        Returns an ordered list of dicts with keys:
          stage, time_s, peak_memory_gb, load_gb_s, method_load_gb_s
        followed by a final 'Total' entry whose time_s, load_gb_s, and
        method_load_gb_s equal the sum of the stage entries.
        """
        times, mems = self._sorted_series()
        stage_rows = []
        for stage_name, t_start, t_end in self.stage_intervals:
            duration = max(0.0, t_end - t_start)
            load, peak_mem = self._integrate_window(times, mems, t_start, t_end)
            method_load = max(0.0, load - floor_gb * duration)
            stage_rows.append({
                'stage': stage_name,
                'time_s': duration,
                'peak_memory_gb': peak_mem,
                'load_gb_s': load,
                'method_load_gb_s': method_load,
            })

        if stage_rows:
            stage_rows.append({
                'stage': 'Total',
                'time_s': sum(r['time_s'] for r in stage_rows),
                'peak_memory_gb': max(r['peak_memory_gb'] for r in stage_rows),
                'load_gb_s': sum(r['load_gb_s'] for r in stage_rows),
                'method_load_gb_s': sum(r['method_load_gb_s'] for r in stage_rows),
            })
        return stage_rows

    def save_load(self, load_path=None, time_interval=None, meta=None):
        load = self.compute_memory_load(time_interval=time_interval)
        if load_path is None:
            return load
        directory = os.path.dirname(load_path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        file_exists = os.path.exists(load_path)
        fields = ['method', 'model', 'dataset', 'task', 'ratio', 'sample_count', 'load_gb_s']
        meta = meta or {}
        row = {
            'method': meta.get('method', ''),
            'model': meta.get('model', ''),
            'dataset': meta.get('dataset', ''),
            'task': meta.get('task', ''),
            'ratio': meta.get('ratio', ''),
            'sample_count': len(self.data),
            'load_gb_s': f"{load:.4f}",
        }
        with open(load_path, 'a', newline='', encoding='utf-8') as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
        return load

    def __enter__(self):
        self.start_monitoring()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.stop_monitoring()
        return False


def monitor_gpu_memory(sample_interval=1.0, save_file_path=None):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            with GPUMonitor(sample_interval, save_file_path):
                return func(*args, **kwargs)
        return wrapper
    return decorator


def create_gpu_monitor(sample_interval=1.0, save_file_path=None):
    return GPUMonitor(sample_interval=sample_interval, save_file_path=save_file_path)
