import time
import threading
import torch
import pandas as pd
from datetime import datetime
from functools import wraps


class GPUMonitor:
    """
    简洁的GPU显存监控器，支持实时监控显存占用情况
    """
    
    def __init__(self, sample_interval=1.0, save_file_path=None):
        """
        初始化监控器
        
        Args:
            sample_interval: 采样间隔（秒）
            save_file_path: 保存监控数据的文件路径，如果为None则不保存文件
        """
        self.sample_interval = sample_interval
        self.save_file_path = save_file_path
        self.monitoring = False
        self.monitor_thread = None
        self.data = []
        self.start_time = None
        
    def _get_gpu_memory_info(self):
        """获取GPU显存信息"""
        if not torch.cuda.is_available():
            return None, None, None
            
        # 获取当前GPU显存使用情况
        memory_allocated = torch.cuda.memory_allocated() / 1024**3  # GB
        memory_reserved = torch.cuda.memory_reserved() / 1024**3   # GB
        
        # 获取GPU总显存（通过PyTorch的方式）
        device = torch.cuda.current_device()
        total_memory = torch.cuda.get_device_properties(device).total_memory / 1024**3  # GB
        
        usage_rate = (memory_reserved / total_memory) * 100 if total_memory > 0 else 0
        
        return memory_allocated, memory_reserved, total_memory, usage_rate
    
    def _monitor_loop(self):
        """监控循环"""
        while self.monitoring:
            current_time = time.time()
            timestamp = datetime.fromtimestamp(current_time).strftime('%H:%M:%S.%f')[:-3]
            elapsed_time = current_time - self.start_time
            
            allocated, reserved, total, usage_rate = self._get_gpu_memory_info()
            
            if allocated is not None:
                record = {
                    'timestamp': timestamp,
                    'elapsed_time': f"{elapsed_time:.2f}s",
                    'memory_allocated_gb': f"{allocated:.3f}",
                    'memory_reserved_gb': f"{reserved:.3f}",
                    'total_memory_gb': f"{total:.3f}",
                    'usage_rate_%': f"{usage_rate:.2f}"
                }
                self.data.append(record)
                
                # 实时打印（可选）
                # print(f"[{timestamp}] GPU显存: {reserved:.3f}GB/{total:.3f}GB ({usage_rate:.2f}%)")
            
            time.sleep(self.sample_interval)
    
    def start_monitoring(self):
        """开始监控"""
        if self.monitoring:
            return
            
        # print(f"开始GPU显存监控，采样间隔: {self.sample_interval}秒")
        self.monitoring = True
        self.start_time = time.time()
        self.data = []
        
        self.monitor_thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.monitor_thread.start()
    
    def stop_monitoring(self):
        """停止监控"""
        if not self.monitoring:
            return
            
        self.monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join(timeout=2.0)
        
        # print(f"停止GPU显存监控，共收集 {len(self.data)} 个数据点")
        
        if self.save_file_path and self.data:
            self._save_data()
        
        return self.data
    
    def _save_data(self):
        """保存监控数据到文件"""
        df = pd.DataFrame(self.data)
        df.to_csv(self.save_file_path, index=False)
        # print(f"监控数据已保存到: {self.save_file_path}")
    
    def get_summary(self):
        """获取监控数据摘要"""
        if not self.data:
            return "没有监控数据"

        reserved_values = [float(d['memory_reserved_gb']) for d in self.data]
        usage_values = [float(d['usage_rate_%']) for d in self.data]

        summary = {
            "监控时长": f"{len(self.data) * self.sample_interval:.2f}秒",
            "数据点数量": len(self.data),
            "平均显存占用": f"{sum(reserved_values) / len(reserved_values):.3f}GB",
            "峰值显存占用": f"{max(reserved_values):.3f}GB",
            "平均使用率": f"{sum(usage_values) / len(usage_values):.2f}%",
            "峰值使用率": f"{max(usage_values):.2f}%"
        }

        return summary

    def compute_memory_load(self, time_interval=None):
        """Integrate GPU memory usage over time, returning load in GB·s.

        Uses `memory_reserved_gb` (steady allocator footprint) by default.
        Set `time_interval` to the actual sampling interval in seconds; if
        omitted, falls back to `self.sample_interval`.
        """
        if not self.data:
            return 0.0

        dt = time_interval if time_interval is not None else self.sample_interval
        values = [float(d.get('memory_reserved_gb', 0.0) or 0.0) for d in self.data]
        return sum(values) * dt

    def save_load(self, load_path=None, time_interval=None, meta=None):
        """Append a one-row CSV with the integrated GPU memory load.

        `meta` (optional dict) supplies identifying columns:
        method / model / dataset / task / ratio.

        Returns the load value (GB·s).
        """
        load = self.compute_memory_load(time_interval=time_interval)
        if load_path is None:
            return load

        import csv as _csv
        import os as _os
        _os.makedirs(_os.path.dirname(load_path) if _os.path.dirname(load_path) else '.', exist_ok=True)
        file_exists = _os.path.exists(load_path)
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
        with open(load_path, 'a', newline='', encoding='utf-8') as f:
            writer = _csv.DictWriter(f, fieldnames=fields)
            if not file_exists:
                writer.writeheader()
            writer.writerow(row)
        return load

    # 上下文管理器支持
    def __enter__(self):
        self.start_monitoring()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        data = self.stop_monitoring()
        if data:
            summary = self.get_summary()
            # print("\n=== GPU显存监控摘要 ===")
            # for key, value in summary.items():
                # print(f"{key}: {value}")
        return False


def monitor_gpu_memory(sample_interval=1.0, save_file_path=None):
    """
    装饰器版本的GPU显存监控
    
    Args:
        sample_interval: 采样间隔（秒）
        save_file_path: 保存监控数据的文件路径，如果为None则不保存文件
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            monitor = GPUMonitor(sample_interval=sample_interval, save_file_path=save_file_path)
            
            with monitor:
                result = func(*args, **kwargs)
            
            return result
        return wrapper
    return decorator


# 简化的使用接口
def create_gpu_monitor(sample_interval=1.0, save_file_path=None):
    """创建GPU监控器的简化接口"""
    return GPUMonitor(sample_interval=sample_interval, save_file_path=save_file_path)
