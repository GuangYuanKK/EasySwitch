"""EasySwitch generation-time reader and product-reference row selection."""
from .student import packed_product_span, run_student


def load_reader(device, adapter_path, budget_path):
    from .loader import load_reader as load
    return load(device, adapter_path, budget_path)


__all__ = ["load_reader", "packed_product_span", "run_student"]
