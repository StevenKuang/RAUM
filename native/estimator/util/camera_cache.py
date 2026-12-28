"""Bound GPU image residency without changing camera selection or optimization."""
from collections import OrderedDict


class CameraCache:
    def __init__(self, capacity=32):
        if capacity < 1:
            raise ValueError('Memory.camera_cache_size must be positive')
        self.capacity = capacity
        self.views = OrderedDict()

    def acquire(self, view):
        old = self.views.pop(view.uid, None)
        if old is not None and old is not view:
            old.release_image_tensors()
        view.ensure_image_tensors()
        self.views[view.uid] = view
        while len(self.views) > self.capacity:
            _, old = self.views.popitem(last=False)
            old.release_image_tensors()

    def clear(self):
        for view in self.views.values():
            view.release_image_tensors()
        self.views.clear()
