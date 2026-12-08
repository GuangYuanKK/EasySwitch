"""Single-GPU generation of continuous, five-second product windows."""


def run(manifest, paths, output):
    from .pipeline import run as render
    return render(manifest, paths, output)
