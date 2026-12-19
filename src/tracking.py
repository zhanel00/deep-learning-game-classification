"""Trackio logging (local only): numbers from web train/val. Phone photos and test rows are never logged.

Dashboard: repo\\tools\\start_trackio.bat  (trackio show --project dssc5113-game-cls)
Data lives in the local Trackio folder (~/.cache/huggingface/trackio); nothing is uploaded:
no space_id / dataset_id / server_url is ever passed.
"""
import os

# no telemetry from gradio / huggingface_hub
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

PROJECT = "dssc5113-game-cls"


class Tracker:
    """Thin wrapper: Tracker(name, group, config).log({...}, step) / .finish(). No-op if trackio is missing."""

    def __init__(self, name, group, config, enabled=True, system=True):
        self.run = None
        if not enabled:
            return
        try:
            import trackio
        except ImportError:
            print("trackio not installed: logging to Trackio is off")
            return
        self.trackio = trackio
        cfg = {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v)) for k, v in config.items()}
        cfg["group"] = group
        self.run = trackio.init(project=PROJECT, name=name, group=group, config=cfg, embed=False,
                                # System tab: CPU %, RAM, GPU util/memory/temperature/power every 10 s (live runs only)
                                auto_log_gpu=system, auto_log_cpu=system, gpu_log_interval=10.0,
                                cpu_log_interval=10.0, capture_console=False)

    def log(self, metrics, step=None):
        if self.run is not None:
            self.trackio.log({k: float(v) for k, v in metrics.items()}, step=step)

    def finish(self):
        if self.run is not None:
            self.trackio.finish()
            self.run = None


def group_for(model, lr=None, chosen_lr=None):
    """pretrained / scratch for runs at the chosen lr; lr_search for the other lr of the grid."""
    if chosen_lr is not None and lr is not None and abs(lr - chosen_lr) > 1e-12:
        return "lr_search"
    return "scratch" if model.startswith("scratch") else "pretrained"
