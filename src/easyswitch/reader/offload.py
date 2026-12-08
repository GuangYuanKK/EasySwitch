"""Page frozen blocks onto CUDA for each forward while keeping exact CPU shadows."""
import gc
from pathlib import Path

import torch


class ExactFrozenBlockOffload:
    def __init__(self, model, device, blocks, *, max_host_bytes=44*2**30):
        if type(blocks) is not int or not 0 <= blocks <= len(model.blocks):
            raise ValueError('offload block count must fit the original model')
        self.device = torch.device(device)
        self.entries, self.handles, self.live = {}, [], set()
        self.loads = self.unloads = 0
        self.host_bytes = 0
        seen = set()
        # Validate the complete prospective inventory before transferring any.
        inventory = []
        for index, block in enumerate(model.blocks[:blocks]):
            entries = []
            for module_name, module in block.named_modules():
                for kind, registry in (('parameter', module._parameters), ('buffer', module._buffers)):
                    for name, tensor in registry.items():
                        if tensor is None or id(tensor) in seen:
                            continue
                        seen.add(id(tensor))
                        if tensor.device != self.device or tensor.requires_grad or torch.is_inference(tensor):
                            raise ValueError('Only original frozen CUDA registered tensors can be offloaded')
                        original = (id(tensor), tensor.dtype, tuple(tensor.shape), tensor.requires_grad, tensor._version)
                        self.host_bytes += tensor.numel()*tensor.element_size()
                        entries.append((f'blocks.{index}.{module_name}.{name}', tensor, original))
            inventory.append((index, entries))
        if self.host_bytes > max_host_bytes:
            raise ValueError(f'CPU block shadow {self.host_bytes} exceeds cgroup-aware cap {max_host_bytes}')
        for index, entries in inventory:
            saved = []
            for name, tensor, original in entries:
                host = tensor.detach().to('cpu', copy=True)
                tensor.data = host
                self._metadata(tensor, original, 'cpu')
                saved.append((name, tensor, host, original))
            self.entries[index] = saved
        torch.cuda.synchronize(self.device)
        gc.collect()
        torch.cuda.empty_cache()
        for index in self.entries:
            block = model.blocks[index]
            self.handles.append(block.register_forward_pre_hook(self._pre(index), with_kwargs=True))
            self.handles.append(block.register_forward_hook(self._post(index), always_call=True))

    @staticmethod
    def _metadata(tensor, original, device_type):
        actual = (id(tensor), tensor.dtype, tuple(tensor.shape), tensor.requires_grad, tensor._version)
        if actual != original or tensor.device.type != device_type:
            raise RuntimeError('Frozen tensor identity/dtype/shape/version/device contract failed')

    def _pre(self, index):
        def before(module, args, kwargs):
            if self.live:
                raise RuntimeError('Offloaded frozen block calls must remain sequential')
            self.live.add(index)
            for name, tensor, host, original in self.entries[index]:
                self._metadata(tensor, original, 'cpu')
                tensor.data = host.to(self.device, non_blocking=False, copy=True)
                self._metadata(tensor, original, 'cuda')
            self.loads += 1
        return before

    def _post(self, index):
        def after(module, args, output):
            if index not in self.live:
                return
            failures = []
            for name, tensor, host, original in self.entries[index]:
                try:
                    self._metadata(tensor, original, 'cuda')
                except BaseException as exc:
                    failures.append(repr(exc))
                finally:
                    tensor.data = host
                self._metadata(tensor, original, 'cpu')
            self.live.remove(index)
            self.unloads += 1
            if failures:
                raise RuntimeError('Exact block unload failed: ' + repr(failures))
        return after

    def receipt(self):
        if self.live or self.loads != self.unloads:
            raise RuntimeError('Offloaded block storage is still active or unbalanced')
        for entries in self.entries.values():
            for name, tensor, host, original in entries:
                self._metadata(tensor, original, 'cpu')
                if tensor.data_ptr() != host.data_ptr():
                    raise RuntimeError('Frozen CPU shadow was replaced: ' + name)
        return dict(offloaded_block_indices=list(self.entries), persistent_host_shadow_bytes=self.host_bytes,
                    block_loads=self.loads, block_unloads=self.unloads)

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


def host_shadow_budget():
    """Reserve room for decoder, loader, and kernel allocations on this host."""
    gib = 2**30
    mem = Path("/proc/meminfo").read_text().splitlines()
    available = next(int(row.split()[1]) * 1024 for row in mem if row.startswith("MemAvailable:"))
    base = Path("/sys/fs/cgroup")
    groups = [base]
    for row in Path("/proc/self/cgroup").read_text().splitlines():
        if row.startswith("0::"):
            group = base / row[3:].lstrip("/")
            groups.extend(parent for parent in (group, *group.parents) if parent.is_relative_to(base))
    for group in groups:
        try:
            limit = (group / "memory.max").read_text().strip()
            if limit == "max":
                continue
            current = int((group / "memory.current").read_text())
            stats = dict(row.split() for row in (group / "memory.stat").read_text().splitlines())
            # Safetensors leaves reclaimable base-model files in page cache.
            # Exclude reclaimable mapped files when calculating the host limit.
            anonymous = int(stats.get("anon", current - int(stats.get("inactive_file", 0))))
            used = max(0, anonymous + int(stats.get("kernel", 0)) + int(stats.get("shmem", 0)))
            available = min(available, int(limit) - used)
        except FileNotFoundError:
            continue
    return max(0, min(44*gib, available - 12*gib))
