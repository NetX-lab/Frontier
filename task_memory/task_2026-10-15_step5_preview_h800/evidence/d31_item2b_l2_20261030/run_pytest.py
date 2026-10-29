"""Use this repository's namespace tests package despite a site-package namesake."""
from pathlib import Path
import sys
from types import ModuleType
root = Path('/data/ycfeng/Frontier/.worktrees/step5-preview')
sys.path[:0] = [str(root), str(root / 'tests/unit')]
package = ModuleType('tests')
package.__path__ = [str(root / 'tests')]
sys.modules['tests'] = package
import pytest
raise SystemExit(pytest.main(sys.argv[1:]))
