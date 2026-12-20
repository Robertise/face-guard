"""Turning an aligned face crop into an embedding, and everything needed to train and test that.

``embedders`` runs a finished model (an ONNX file) on the CPU. Training code lives in
``faceguard.train``, benchmark scoring in ``faceguard.eval``, and the network definitions in
``faceguard.models``.
"""
