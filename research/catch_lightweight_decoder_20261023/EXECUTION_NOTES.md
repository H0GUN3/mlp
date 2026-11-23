# Execution notes

- Initial diagnostic preflight failed Pyright because an expanded arbitrary
  dictionary could collide with NumPy's `allow_pickle` keyword. Replaced it with
  explicit named arrays. No diagnostic inference had run before that failure.
- Initial decoder preflight rejected untyped buffer access and indexing a generic
  Sequential module for its final weight. Added Tensor buffer annotations and
  initialized a named Linear layer. No student fitting had run.
- The first teacher-cache process imported the earlier experiment's `diagnose.py`
  because the shared helper added that directory to sys.path. It failed with
  `ImportError: cannot import name 'representations'`. Put the current experiment
  directory first for that import. The failure occurred before cache collection.
- Both runtime tests and both decoder tests passed. No tests were skipped or
  weakened. Existing diagnosis outputs are retained and were not rerun after
  these unrelated decoder/cache fixes.
