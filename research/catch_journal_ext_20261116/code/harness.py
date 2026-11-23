"""Official CATCH minus its unused `test_labels` lists (PROTOCOL.md, slr-exec 2026-11-20).

The vendor file is untouched. detect_label/detect_score are rebuilt from the vendor source with only the
`test_labels = []` / `test_labels.append(batch_y)` lines dropped, and run with the vendor module's globals, so
every other statement (and the `frequency_criterion` patch used by gate.measure) is exactly the official code.
"""

import inspect
import textwrap

from gate import CATCH_MODULE

DROPPED = ("test_labels = []", "test_labels.append(batch_y)")


def without_label_lists(function, expected_drops):
    kept, dropped = [], []
    for line in textwrap.dedent(inspect.getsource(function)).splitlines():
        (dropped if line.strip() in DROPPED else kept).append(line)
    if len(dropped) != expected_drops:
        raise AssertionError(f"{function.__name__}: dropped {dropped}, expected {expected_drops} lines")
    namespace = {}
    exec(compile("\n".join(kept), f"{CATCH_MODULE.__file__}::{function.__name__}[no label lists]", "exec"),
         vars(CATCH_MODULE), namespace)
    return namespace[function.__name__]


class CATCHNoLabelLists(CATCH_MODULE.CATCH):
    detect_label = without_label_lists(CATCH_MODULE.CATCH.detect_label, 4)
    detect_score = without_label_lists(CATCH_MODULE.CATCH.detect_score, 2)


IMPLEMENTATIONS = {"official": CATCH_MODULE.CATCH, "harness": CATCHNoLabelLists}
