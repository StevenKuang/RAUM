"""Lossless, ordered RGB history with bounded resident memory."""
from collections.abc import MutableMapping
from pathlib import Path
import tempfile

import numpy as np
import torch


class DiskFrameStore(MutableMapping):
    def __init__(self, directory):
        Path(directory).mkdir(parents=True, exist_ok=True)
        self._temporary = tempfile.TemporaryDirectory(prefix='rgb-history-', dir=directory)
        self.directory = Path(self._temporary.name)
        self._paths = {}
        self._layouts = {}
        self._next_id = 0

    def __getitem__(self, key):
        # Copy-on-write mapping is writable to torch, but cannot alter history.
        data = torch.from_numpy(np.load(self._paths[key], mmap_mode='c', allow_pickle=False))
        return data.permute(self._layouts[key])

    def __setitem__(self, key, image):
        if image.dtype != torch.uint8 or image.device.type != 'cpu':
            raise ValueError('RGB history requires CPU uint8 tensors')
        path = self._paths.get(key)
        if path is None:
            path = self.directory / f'{self._next_id:09d}.npy'
            self._next_id += 1
        # Preserve the dense prepared image's physical layout as well as pixels.
        # In particular, prepare_image returns interleaved RGB strides; changing
        # those during replay can select a different convolution kernel.
        order = sorted(range(image.ndim),
                       key=lambda axis: (image.stride()[axis], image.shape[axis]), reverse=True)
        inverse = tuple(order.index(axis) for axis in range(image.ndim))
        # Fully write before publishing an entry; input storage is never retained.
        with tempfile.NamedTemporaryFile(dir=self.directory, suffix='.npy', delete=False) as f:
            temporary = Path(f.name)
            np.save(f, image.detach().permute(order).numpy(), allow_pickle=False)
        temporary.replace(path)
        self._paths[key] = path
        self._layouts[key] = inverse

    def __delitem__(self, key):
        self._paths.pop(key).unlink()
        del self._layouts[key]

    def __iter__(self):
        return iter(self._paths)

    def __len__(self):
        return len(self._paths)

    def close(self):
        self._temporary.cleanup()
        self._paths.clear()
        self._layouts.clear()
