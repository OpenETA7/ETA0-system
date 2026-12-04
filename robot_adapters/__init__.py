"""Lazy backend factories: importing the registry never connects hardware."""
BACKENDS = ('libero', 'piper')


def create_adapter(name, **kwargs):
    if name == 'libero':
        from rollout_libero_minimal import LiberoAdapter
        return LiberoAdapter(**kwargs)
    if name == 'piper':
        from .piper import PiperAdapter
        return PiperAdapter(**kwargs)
    raise ValueError('Unknown robot backend: ' + name)
