"""Neural network definitions and the code that exports them for the CPU runtime.

Importing this package does not import PyTorch; the modules inside do, so they are only loaded
by the commands that need them (`faceguard export ...`, training).
"""
