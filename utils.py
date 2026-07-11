import time
import torch
import numpy as np


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility across all libraries."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def b2mb(bytes_val: float) -> float:
    """Convert bytes to megabytes."""
    return bytes_val / (1024 ** 2)


def b2gb(bytes_val: float) -> float:
    """Convert bytes to gigabytes."""
    return bytes_val / (1024 ** 3)


def tensor_gpu_bytes(t: torch.Tensor) -> int:
    """Calculate GPU memory size of a tensor in bytes."""
    if t is not None and t.is_cuda:
        return t.nelement() * t.element_size()
    return 0


def measure_graph_data_bytes(data, unlearned_data=None) -> int:
    """Measure total GPU memory of graph data tensors, avoiding double-counting shared tensors."""
    total = 0
    seen_ptrs = set()
    for d in [data, unlearned_data]:
        if d is None:
            continue
        for key in d.keys():
            attr = getattr(d, key, None)
            if isinstance(attr, torch.Tensor) and attr.is_cuda:
                ptr = attr.data_ptr()
                if ptr not in seen_ptrs:
                    total += tensor_gpu_bytes(attr)
                    seen_ptrs.add(ptr)
    return total


def measure_model_param_bytes(model) -> int:
    """Measure GPU memory of model parameters and buffers."""
    total = 0
    seen = set()
    for p in model.parameters():
        if p.is_cuda and p.data_ptr() not in seen:
            total += tensor_gpu_bytes(p.data)
            seen.add(p.data_ptr())
    for b in model.buffers():
        if b.is_cuda and b.data_ptr() not in seen:
            total += tensor_gpu_bytes(b)
            seen.add(b.data_ptr())
    return total


def measure_optimizer_state_bytes(optimizer) -> int:
    """Measure GPU memory of optimizer state (momentum, variance buffers, etc.)."""
    total = 0
    for group in optimizer.param_groups:
        for p in group['params']:
            state = optimizer.state.get(p, {})
            for val in state.values():
                if isinstance(val, torch.Tensor) and val.is_cuda:
                    total += tensor_gpu_bytes(val)
    return total


def count_model_parameters(model, trainable_only: bool = False) -> int:
    """Count total parameters in model."""
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def count_dora_parameters(model) -> int:
    """Count DoRA (Weight-Decomposed Low-Rank Adaptation) trainable parameters."""
    total = 0
    for dora_module in model.dora_modules:
        if dora_module is not None:
            out_features, in_features = dora_module.lora_A.shape
            rank = dora_module.rank
            total += out_features * rank + rank * in_features + 1
    return total


def count_module_parameters(module) -> int:
    """Count parameters of a single nn.Module (or 0 if None)."""
    if module is None:
        return 0
    return sum(p.numel() for p in module.parameters())


def count_modules_parameters(modules) -> int:
    """Sum parameters over an iterable of nn.Modules (skip None entries)."""
    return sum(count_module_parameters(m) for m in modules)


class ParameterBreakdown:
    """Container for the tunable-parameter breakdown of an unlearning method.

    Attributes:
        method: Name of the unlearning method.
        base_params: Parameters of the trained base model that are updated.
        module_params: Parameters of auxiliary modules (DoRA, DEL, GATE, ...).
        extra_count: Multiplier for ensemble-style methods (e.g. GraphEraser shards).
    """

    def __init__(self, method: str, base_params: int = 0,
                 module_params: int = 0, extra_count: int = 1):
        self.method = method
        self.base_params = base_params
        self.module_params = module_params
        self.extra_count = extra_count

    @property
    def total(self) -> int:
        return (self.base_params + self.module_params) * self.extra_count

    def to_dict(self) -> dict:
        return {
            'method': self.method,
            'base_params': self.base_params,
            'module_params': self.module_params,
            'extra_count': self.extra_count,
            'total_params': self.total,
        }

    def __str__(self) -> str:
        ratio = (self.total / self.base_params * 100) if self.base_params else 0.0
        return (f"{self.method}: base={self.base_params:,}, "
                f"module={self.module_params:,}, "
                f"extra={self.extra_count}, total={self.total:,} ({ratio:.2f}% of base)")


def count_parameters_of_modules(modules) -> int:
    """Alias kept for backward compatibility with the previous interface."""
    return count_modules_parameters(modules)


class MemoryTracker:
    """
    Unified tracker for cumulative memory load across LightGU stages.
    Measures time-integral of VRAM usage (GB·s) for each memory component.
    """
    
    STAGES = ['Stage 1', 'Stage 2', 'Stage 3', 'Stage 4']
    COMPONENTS = ['graph_data', 'model_params', 'optimizer_states', 'activations_grads']
    
    def __init__(self):
        self.stage_loads = {s: {c: 0.0 for c in self.COMPONENTS} for s in self.STAGES}
        self.stage_times = {s: 0.0 for s in self.STAGES}
        self.current_stage = None
        self.stage_start_memory = 0.0
        self.stage_start_time = 0.0
        
    def start_stage(self, stage_name: str) -> None:
        """Begin tracking a stage."""
        torch.cuda.synchronize()
        self.current_stage = stage_name
        self.stage_start_memory = torch.cuda.memory_allocated()
        self.stage_start_time = time.time()
        
    def end_stage(self) -> None:
        """End tracking current stage."""
        torch.cuda.synchronize()
        if self.current_stage is None:
            return
        self.stage_times[self.current_stage] = time.time() - self.stage_start_time
        self.current_stage = None
        
    def record_snapshot(self, stage_name: str, graph_bytes: int, model_bytes: int, 
                       optim_bytes: int, act_grad_bytes: int) -> None:
        """Record memory snapshot for a stage in GB."""
        self.stage_loads[stage_name] = {
            'graph_data': b2gb(graph_bytes),
            'model_params': b2gb(model_bytes),
            'optimizer_states': b2gb(optim_bytes),
            'activations_grads': b2gb(act_grad_bytes)
        }
    
    def get_cumulative_loads(self) -> dict:
        """Compute cumulative loads across stages."""
        cumulative = {}
        cum_values = {c: 0.0 for c in self.COMPONENTS}
        
        for stage in self.STAGES:
            for comp in self.COMPONENTS:
                cum_values[comp] += self.stage_loads[stage][comp]
            cumulative[stage] = {**cum_values, 'total': sum(cum_values.values())}
        
        return cumulative
    
    def format_latex_table(self) -> str:
        """Generate LaTeX table for tb:memory_load."""
        cumulative = self.get_cumulative_loads()
        lines = [
            "\\begin{table}[!t]",
            "  \\centering",
            "  \\caption{Cumulative Load (GB$\\cdot$s) of each memory component "
            "accumulated through the four unlearning stages.}",
            "  \\label{tb:memory_load}",
            "  \\begin{tabular}{lcccc}",
            "    \\toprule",
            "    \\textbf{Component} & \\textbf{Stage 1} & \\textbf{Stage 2} & "
            "\\textbf{Stage 3} & \\textbf{Stage 4} \\\\",
            "    \\midrule",
        ]
        
        component_labels = [
            ('graph_data', 'Graph Data'),
            ('model_params', 'Model Parameters'),
            ('optimizer_states', 'Optimizer States'),
            ('activations_grads', 'Activations \\& Gradients'),
            ('total', '\\textbf{Total}')
        ]
        
        for comp_key, label in component_labels:
            row = f"    {label}"
            for stage in self.STAGES:
                row += f" & {cumulative[stage][comp_key]:.2f}"
            row += " \\\\"
            lines.append(row)
        
        lines.extend([
            "    \\bottomrule",
            "  \\end{tabular}",
            "\\end{table}"
        ])
        return "\n".join(lines)
    
    def format_output(self) -> str:
        """Format output for console logging."""
        cumulative = self.get_cumulative_loads()
        lines = [
            "",
            "=" * 90,
            "tb:memory_load - Cumulative Load (GB·s) by Stage",
            "=" * 90,
            f"{'Component':<25} {'Stage 1':>12} {'Stage 2':>12} {'Stage 3':>12} {'Stage 4':>12}",
            "-" * 90,
        ]
        
        for comp, label in [('graph_data', 'Graph Data'),
                           ('model_params', 'Model Parameters'),
                           ('optimizer_states', 'Optimizer States'),
                           ('activations_grads', 'Activations & Gradients')]:
            row = f"{label:<25}"
            for stage in self.STAGES:
                row += f"{cumulative[stage][comp]:>12.2f}"
            lines.append(row)
        
        lines.extend([
            "-" * 90,
            f"{'Total':<25}",
        ])
        
        total_row = f"{'Total':<25}"
        for stage in self.STAGES:
            total_row += f"{cumulative[stage]['total']:>12.2f}"
        lines.append(total_row)
        lines.append("=" * 90)
        
        return "\n".join(lines)
    
    def save_to_csv(self, output_path: str) -> str:
        """Save cumulative loads to CSV file."""
        import csv
        import os
        
        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        cumulative = self.get_cumulative_loads()
        
        with open(output_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Component', 'Stage 1', 'Stage 2', 'Stage 3', 'Stage 4', 'Unit'])
            
            for comp, label, unit in [
                ('graph_data', 'Graph Data', 'GB·s'),
                ('model_params', 'Model Parameters', 'GB·s'),
                ('optimizer_states', 'Optimizer States', 'GB·s'),
                ('activations_grads', 'Activations & Gradients', 'GB·s'),
                ('total', 'Total', 'GB·s')
            ]:
                row = [label]
                for stage in self.STAGES:
                    row.append(f"{cumulative[stage][comp]:.2f}")
                row.append(unit)
                writer.writerow(row)
        
        return output_path
