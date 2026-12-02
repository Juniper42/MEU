import csv
import os
import threading
import time
from datetime import datetime
from functools import wraps

import pandas as pd
import torch


class GPUMonitor:
    def __init__(self, sample_interval=1.0, save_file_path=None):
        self.sample_interval = sample_interval
        self.save_file_path = save_file_path
        self.monitoring = False
        self.monitor_thread = None
        self.data = []
        self.start_time = None

    def _get_gpu_memory_info(self):
        if not torch.cuda.is_available():
            return None, None, None
        allocated = torch.cuda.memory_allocated() / 1024 ** 3
        reserved = torch.cuda.memory_reserved() / 1024 ** 3
        device = torch.cuda.current_device()
        total = torch.cuda.get_device_properties(device).total_memory / 1024 ** 3
        usage_rate = reserved / total * 100 if total > 0 else 0.0
        return allocated, reserved, usage_rate

    def _monitor_loop(self):
        while self.monitoring:
            current_time = time.time()
            allocated, reserved, usage_rate = self._get_gpu_memory_info()
            if allocated is not None:
                self.data.append({
                    'timestamp': datetime.fromtimestamp(current_time).strftime('%H:%M:%S.%f')[:-3],
                    'elapsed_time': f"{current_time - self.start_time:.4f}",
                    'memory_allocated_gb': f"{allocated:.6f}",
                    'memory_reserved_gb': f"{reserved:.6f}",
                    'usage_rate_percent': f"{usage_rate:.4f}",
                })
            time.sleep(self.sample_interval)

    def start_monitoring(self):
        if self.monitoring:
            return
        self.monitoring = True
        self.start_time = time.time()
        self.data = []
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()

    def stop_monitoring(self):
        if not self.monitoring:
            return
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
        interval = time_interval if time_interval is not None else self.sample_interval
        return sum(float(record['memory_reserved_gb']) for record in self.data) * interval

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
