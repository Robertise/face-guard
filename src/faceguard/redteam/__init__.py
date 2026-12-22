"""Red-team study of the face recogniser: an attack, two defenses and their evaluation.

* :mod:`~faceguard.redteam.target`: the system under test. ``legacy`` is the coursework system
  every recorded result was measured on; ``faceguard`` is the new pipeline (transfer check).
* :mod:`~faceguard.redteam.attack`: adversarial eyeglasses (shape, EOT, printability,
  optimisation, the configuration ladder, evaluation, print export).
* :mod:`~faceguard.redteam.analysis`: where the fake identity lives (signatures).
* :mod:`~faceguard.redteam.defense`: the band purifier, the adaptive ring attacker and the
  certified multi-mask defense.
* :mod:`~faceguard.redteam.demo`: video render and the per-frame engine of the live demo.
* :mod:`~faceguard.redteam.eval`: metrics, run folders and the transfer check.
* :mod:`~faceguard.redteam.tools`: gallery builder and frame mask from a photo.

Write-up: ``docs/redteam/EXPERIMENTS.md``; commands: ``docs/redteam/REPRODUCE.md``.
Needs the ``redteam`` extra (torch).
"""
