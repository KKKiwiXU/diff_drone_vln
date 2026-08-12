"""
Dataset loader for pre-generated scenes with A*-validated paths.

Supports lazy chunk loading and random segment sampling for training.
"""

import json
import math
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

try:
    from diff_phys_vln.path_planning import (
        compute_path_length, interpolate_along_path,
    )
except ImportError:
    from path_planning import (
        compute_path_length, interpolate_along_path,
    )


class SceneDataset:
    """Lazy-loading scene dataset stored as chunked .npz files.

    Parameters
    ----------
    dataset_dir : str or Path
        Directory containing index.json and chunk_*.npz files.
    segment_length : float
        Length of each training segment in metres (default 4.0).
    device : torch.device
        Target device for output tensors.
    """

    def __init__(self, dataset_dir: str, segment_length: float = 4.0,
                 device: torch.device = torch.device("cpu")):
        self.root = Path(dataset_dir)
        with open(self.root / "index.json") as f:
            self.index = json.load(f)

        self.n_scenes = self.index["n_scenes"]
        self.chunk_size = self.index["chunk_size"]
        self.chunk_files = self.index["chunk_files"]
        self.segment_length = segment_length
        self.device = device

        self._chunk_cache: Dict[int, dict] = {}
        self._max_cache = 5

        # Build segment index: (scene_id, start_distance, end_distance)
        self._segments = []
        for chunk_id, cfile in enumerate(self.chunk_files):
            chunk = self._load_chunk(chunk_id)
            n = chunk["path_lengths"].shape[0]
            base = chunk_id * self.chunk_size
            for i in range(n):
                sid = base + i
                if sid >= self.n_scenes:
                    break
                plen = float(chunk["path_lengths"][i])
                d = 0.0
                while d < plen - 0.05:
                    end_d = min(d + segment_length, plen)
                    self._segments.append((sid, d, end_d))
                    d = end_d
        self.n_segments = len(self._segments)

        print(f"[Dataset] {self.n_scenes} scenes, "
              f"{self.n_segments} segments ({segment_length}m each), "
              f"path mean={self.index['path_length_stats']['mean']:.1f}m")

    def _load_chunk(self, chunk_id: int) -> dict:
        if chunk_id in self._chunk_cache:
            return self._chunk_cache[chunk_id]
        path = self.root / self.chunk_files[chunk_id]
        data = dict(np.load(str(path)))
        if len(self._chunk_cache) >= self._max_cache:
            oldest = min(self._chunk_cache.keys())
            del self._chunk_cache[oldest]
        self._chunk_cache[chunk_id] = data
        return data

    def _get_scene(self, scene_id: int) -> dict:
        chunk_id = scene_id // self.chunk_size
        local_id = scene_id % self.chunk_size
        chunk = self._load_chunk(chunk_id)
        return {
            "circles": chunk["circles"][local_id],
            "rectangles": chunk["rectangles"][local_id],
            "capsules": chunk["capsules"][local_id],
            "triangles": chunk["triangles"][local_id],
            "start": chunk["starts"][local_id],
            "goal": chunk["goals"][local_id],
            "margin": chunk["margins"][local_id],
            "path": chunk["paths"][local_id],
            "path_n_waypoints": int(chunk["path_n_waypoints"][local_id]),
            "path_length": float(chunk["path_lengths"][local_id]),
        }

    def sample_batch(self, batch_size: int, rng: np.random.Generator
                     ) -> dict:
        """Sample a batch of random segments and return tensors.

        Returns dict with keys: circles, rectangles, capsules, triangles,
        states (B, 3), goals (B, 2), margins (B,),
        scene_ids (list[int]), seg_start_d (list[float]),
        seg_end_d (list[float]) — ready for env.reset_from_data().
        """
        seg_indices = rng.integers(0, self.n_segments, size=batch_size)

        circles_list = []
        rectangles_list = []
        capsules_list = []
        triangles_list = []
        states = np.zeros((batch_size, 3), dtype=np.float32)
        goals = np.zeros((batch_size, 2), dtype=np.float32)
        margins = np.zeros(batch_size, dtype=np.float32)
        scene_ids = []
        seg_start_d = []
        seg_end_d = []

        for b, seg_idx in enumerate(seg_indices):
            scene_id, start_d, end_d = self._segments[seg_idx]
            scene = self._get_scene(scene_id)

            circles_list.append(scene["circles"])
            rectangles_list.append(scene["rectangles"])
            capsules_list.append(scene["capsules"])
            triangles_list.append(scene["triangles"])

            n_wp = scene["path_n_waypoints"]
            path = scene["path"][:n_wp]

            start_pt = interpolate_along_path(path, start_d)
            end_pt = interpolate_along_path(path, end_d)
            heading = rng.uniform(0, 2 * math.pi)

            states[b] = [start_pt[0], start_pt[1], heading]
            goals[b] = end_pt
            margins[b] = scene["margin"]
            scene_ids.append(int(scene_id))
            seg_start_d.append(float(start_d))
            seg_end_d.append(float(end_d))

        dev = self.device
        return {
            "circles": torch.from_numpy(
                np.stack(circles_list)).to(dev),
            "rectangles": torch.from_numpy(
                np.stack(rectangles_list)).to(dev),
            "capsules": torch.from_numpy(
                np.stack(capsules_list)).to(dev),
            "triangles": torch.from_numpy(
                np.stack(triangles_list)).to(dev),
            "states": torch.from_numpy(states).to(dev),
            "goals": torch.from_numpy(goals).to(dev),
            "margins": torch.from_numpy(margins).to(dev),
            "scene_ids": scene_ids,
            "seg_start_d": seg_start_d,
            "seg_end_d": seg_end_d,
        }
