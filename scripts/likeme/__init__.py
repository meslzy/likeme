"""likeme: learn a user's writing voice and draft in it.

Two execution paths with different dependency budgets:

* Hot path (``capture.py``) runs on every prompt. Stdlib only. Import cost,
  not install cost, is the binding constraint here. It reaches ``filters``,
  ``redact``, ``store``, ``simhash``, ``outliers`` and ``paths``; every one of
  those, and anything they import, must stay stdlib-only.
* Cold path (``likeme_cli.py`` and the modules only it imports, currently
  ``mail`` and ``render``) runs on demand and may use pinned third-party
  libraries -- guarded by a try/except so the package still imports without a
  resolved venv.

The split is enforced by ``tests/test_hot_path.py`` rather than by convention.
"""

__version__ = "1.1.0"
