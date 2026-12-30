import time

import numpy as np
import torch


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def b2mb(bytes_val: float) -> float:
    return bytes_val / (1024 ** 2)


def b2gb(bytes_val: float) -> float:
    return bytes_val / (1024 ** 3)


def tensor_gpu_bytes(tensor: torch.Tensor) -> int:
    if tensor is not None and tensor.is_cuda:
        return tensor.nelement() * tensor.element_size()
    return 0


def measure_graph_data_bytes(data, unlearned_data=None) -> int:
    total = 0
    seen_ptrs = set()
    for graph in [data, unlearned_data]:
        if graph is None:
            continue
        for key in graph.keys():
            attribute = getattr(graph, key, None)
            if isinstance(attribute, torch.Tensor) and attribute.is_cuda:
                pointer = attribute.data_ptr()
                if pointer not in seen_ptrs:
                    total += tensor_gpu_bytes(attribute)
                    seen_ptrs.add(pointer)
    return total


def measure_model_param_bytes(model) -> int:
    total = 0
    seen = set()
    for parameter in model.parameters():
        if parameter.is_cuda and parameter.data_ptr() not in seen:
            total += tensor_gpu_bytes(parameter.data)
            seen.add(parameter.data_ptr())
    for buffer in model.buffers():
        if buffer.is_cuda and buffer.data_ptr() not in seen:
            total += tensor_gpu_bytes(buffer)
            seen.add(buffer.data_ptr())
    return total


def measure_optimizer_state_bytes(optimizer) -> int:
    total = 0
    for group in optimizer.param_groups:
        for parameter in group['params']:
            for value in optimizer.state.get(parameter, {}).values():
                if isinstance(value, torch.Tensor) and value.is_cuda:
                    total += tensor_gpu_bytes(value)
    return total


def count_model_parameters(model, trainable_only: bool = False) -> int:
    if trainable_only:
        return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return sum(parameter.numel() for parameter in model.parameters())


def count_aese_parameters(model) -> int:
    return sum(aese.coefficient.numel() for aese in model.aeses)


def count_module_parameters(module) -> int:
    if module is None:
        return 0
    return sum(parameter.numel() for parameter in module.parameters())


def count_modules_parameters(modules) -> int:
    return sum(count_module_parameters(module) for module in modules)


class ParameterBreakdown:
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
        ratio = self.total / self.base_params * 100 if self.base_params else 0.0
        return (
            f"{self.method}: base={self.base_params:,}, module={self.module_params:,}, "
            f"extra={self.extra_count}, total={self.total:,} ({ratio:.2f}% of base)"
        )


def count_parameters_of_modules(modules) -> int:
    return count_modules_parameters(modules)


class MemoryTracker:
    STAGES = ['Stage 1', 'Stage 2', 'Stage 3', 'Stage 4']
    COMPONENTS = ['graph_data', 'model_params', 'optimizer_states', 'activations_grads']

    def __init__(self):
        self.stage_loads = {stage: {component: 0.0 for component in self.COMPONENTS} for stage in self.STAGES}
        self.stage_times = {stage: 0.0 for stage in self.STAGES}
        self.current_stage = None
        self.stage_start_time = 0.0

    @staticmethod
    def _synchronize():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def start_stage(self, stage_name: str) -> None:
        self._synchronize()
        self.current_stage = stage_name
        self.stage_start_time = time.time()

    def end_stage(self) -> None:
        self._synchronize()
        if self.current_stage is None:
            return
        self.stage_times[self.current_stage] = time.time() - self.stage_start_time
        self.current_stage = None

    def record_snapshot(self, stage_name: str, graph_bytes: int, model_bytes: int,
                        optimizer_bytes: int, activation_gradient_bytes: int) -> None:
        duration = self.stage_times[stage_name]
        self.stage_loads[stage_name] = {
            'graph_data': b2gb(graph_bytes) * duration,
            'model_params': b2gb(model_bytes) * duration,
            'optimizer_states': b2gb(optimizer_bytes) * duration,
            'activations_grads': b2gb(activation_gradient_bytes) * duration,
        }

    def get_stage_loads(self) -> dict:
        return {
            stage: {**loads, 'total': sum(loads.values())}
            for stage, loads in self.stage_loads.items()
        }

    def get_cumulative_loads(self) -> dict:
        cumulative = {}
        running = {component: 0.0 for component in self.COMPONENTS}
        for stage in self.STAGES:
            for component in self.COMPONENTS:
                running[component] += self.stage_loads[stage][component]
            cumulative[stage] = {**running, 'total': sum(running.values())}
        return cumulative

    def format_latex_table(self) -> str:
        stage_loads = self.get_stage_loads()
        lines = [
            "\\begin{table}[!t]",
            "  \\centering",
            "  \\caption{Memory Load (GB$\\cdot$s) by unlearning stage.}",
            "  \\label{tb:memory_load}",
            "  \\begin{tabular}{lcccc}",
            "    \\toprule",
            "    \\textbf{Component} & \\textbf{Stage 1} & \\textbf{Stage 2} & \\textbf{Stage 3} & \\textbf{Stage 4} \\\\",
            "    \\midrule",
        ]
        component_labels = [
            ('graph_data', 'Graph Data'),
            ('model_params', 'Model Parameters'),
            ('optimizer_states', 'Optimizer States'),
            ('activations_grads', 'Activations \\& Gradients'),
            ('total', '\\textbf{Total}'),
        ]
        for component, label in component_labels:
            row = f"    {label}"
            for stage in self.STAGES:
                row += f" & {stage_loads[stage][component]:.2f}"
            lines.append(row + " \\\\")
        lines.extend([
            "    \\bottomrule",
            "  \\end{tabular}",
            "\\end{table}",
        ])
        return "\n".join(lines)

    def format_output(self) -> str:
        stage_loads = self.get_stage_loads()
        lines = [
            "",
            "=" * 90,
            "Memory Load (GB·s) by Stage",
            "=" * 90,
            f"{'Component':<25} {'Stage 1':>12} {'Stage 2':>12} {'Stage 3':>12} {'Stage 4':>12}",
            "-" * 90,
        ]
        for component, label in [
            ('graph_data', 'Graph Data'),
            ('model_params', 'Model Parameters'),
            ('optimizer_states', 'Optimizer States'),
            ('activations_grads', 'Activations & Gradients'),
            ('total', 'Total'),
        ]:
            row = f"{label:<25}"
            for stage in self.STAGES:
                row += f"{stage_loads[stage][component]:>12.2f}"
            lines.append(row)
        lines.append("=" * 90)
        return "\n".join(lines)

    def save_to_csv(self, output_path: str) -> str:
        import csv
        import os

        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        stage_loads = self.get_stage_loads()
        with open(output_path, 'w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(['Component', 'Stage 1', 'Stage 2', 'Stage 3', 'Stage 4', 'Unit'])
            for component, label in [
                ('graph_data', 'Graph Data'),
                ('model_params', 'Model Parameters'),
                ('optimizer_states', 'Optimizer States'),
                ('activations_grads', 'Activations & Gradients'),
                ('total', 'Total'),
            ]:
                row = [label]
                row.extend(f"{stage_loads[stage][component]:.6f}" for stage in self.STAGES)
                row.append('GB·s')
                writer.writerow(row)
        return output_path


class StageMemoryProfiler:
    """Aggregates stage-wise Time, Peak Memory, Load, and Method Load (Table V)."""

    def __init__(self):
        self.runs = {}  # method -> list of stage_rows lists
        self.floors = []

    def add_run(self, method_name: str, stage_rows: list, floor_gb: float = 0.0) -> None:
        self.runs.setdefault(method_name, []).append(stage_rows)
        self.floors.append(float(floor_gb))

    def average_floor_gb(self) -> float:
        return sum(self.floors) / len(self.floors) if self.floors else 0.0

    def get_averaged_rows(self) -> list:
        """Return averaged per-(method, stage) rows across all recorded runs."""
        averaged = []
        for method_name, method_runs in self.runs.items():
            if not method_runs:
                continue
            stage_names = [row['stage'] for row in method_runs[0]]
            for idx, stage_name in enumerate(stage_names):
                matching = [
                    run[idx] for run in method_runs
                    if idx < len(run) and run[idx]['stage'] == stage_name
                ]
                count = max(1, len(matching))
                averaged.append({
                    'method': method_name,
                    'stage': stage_name,
                    'time_s': sum(r['time_s'] for r in matching) / count,
                    'peak_memory_gb': sum(r['peak_memory_gb'] for r in matching) / count,
                    'load_gb_s': sum(r['load_gb_s'] for r in matching) / count,
                    'method_load_gb_s': sum(r['method_load_gb_s'] for r in matching) / count,
                })
        return averaged

    def format_output(self) -> str:
        rows = self.get_averaged_rows()
        lines = [
            "",
            "=" * 92,
            f"Stage-wise Memory Profile (Shared Floor M_0 = {self.average_floor_gb():.2f} GB)",
            "=" * 92,
            f"{'Method':<10} {'Stage':<18} {'Time (s)':>12} {'Memory (GB)':>14} "
            f"{'Load (GB·s)':>14} {'Method Load':>14}",
            "-" * 92,
        ]
        prev_method = None
        for row in rows:
            if prev_method is not None and row['method'] != prev_method:
                lines.append("-" * 92)
            lines.append(
                f"{row['method']:<10} {row['stage']:<18} "
                f"{row['time_s']:>12.2f} {row['peak_memory_gb']:>14.2f} "
                f"{row['load_gb_s']:>14.2f} {row['method_load_gb_s']:>14.2f}"
            )
            prev_method = row['method']
        lines.append("=" * 92)
        return "\n".join(lines)

    def format_latex_table(self, caption=None) -> str:
        rows = self.get_averaged_rows()
        if caption is None:
            caption = (
                "Memory profile by stage. Memory reports peak GPU memory within a stage. "
                "Method Load subtracts the shared memory floor integrated over the stage duration. "
                "The TCGU profile excludes its one-time pre-condensation stage."
            )
        lines = [
            "\\begin{table}[!t]",
            "  \\centering",
            f"  \\caption{{{caption}}}",
            "  \\label{tb:memory_stage}",
            "  \\resizebox{\\linewidth}{!}{%",
            "  \\begin{tabular}{l l cccc}",
            "    \\toprule",
            "    \\textbf{Method} & \\textbf{Stage} & \\makecell{\\textbf{Time (s)}} & "
            "\\makecell{\\textbf{Memory (GB)}} & \\makecell{\\textbf{Load (GB$\\cdot$s)}} & "
            "\\makecell{\\textbf{Method Load (GB$\\cdot$s)}} \\\\",
            "    \\midrule",
        ]
        methods_order = []
        grouped = {}
        for row in rows:
            if row['method'] not in grouped:
                methods_order.append(row['method'])
                grouped[row['method']] = []
            grouped[row['method']].append(row)

        for m_idx, method in enumerate(methods_order):
            m_rows = grouped[method]
            if m_idx > 0:
                lines.append("    \\midrule")
            lines.append(f"    \\multirow{{{len(m_rows)}}}{{*}}{{{method}}}")
            for row in m_rows:
                stage_tex = row['stage'].replace('Fisher on G', 'Fisher on $\\mathcal{G}$')
                lines.append(
                    f"      & {stage_tex} & {row['time_s']:.2f} & {row['peak_memory_gb']:.2f} "
                    f"& {row['load_gb_s']:.2f} & {row['method_load_gb_s']:.2f} \\\\"
                )

        lines.extend([
            "    \\bottomrule",
            "  \\end{tabular}%",
            "  }",
            "\\end{table}",
        ])
        return "\n".join(lines)

    def save_to_csv(self, output_path: str) -> str:
        import csv
        import os

        os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
        rows = self.get_averaged_rows()
        floor_gb = self.average_floor_gb()
        with open(output_path, 'w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow([
                'Method', 'Stage', 'Time_s', 'Peak_Memory_GB',
                'Load_GB_s', 'Method_Load_GB_s', 'Shared_Floor_GB',
            ])
            for row in rows:
                writer.writerow([
                    row['method'],
                    row['stage'],
                    f"{row['time_s']:.6f}",
                    f"{row['peak_memory_gb']:.6f}",
                    f"{row['load_gb_s']:.6f}",
                    f"{row['method_load_gb_s']:.6f}",
                    f"{floor_gb:.6f}",
                ])
        return output_path
