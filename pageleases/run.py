"""隔离模式启动器：python -I run.py <subcommand> ...

``-I`` 会忽略 PYTHONPATH，因此这里显式把本目录加入 sys.path，
保证在 Windows Python 3.12 下无需安装即可运行 pageleases 包。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Windows 控制台默认可能是 GBK 代码页；统一按 UTF-8 输出，无法编码时替换，
# 保证中文报告不会因代码页问题中断（-I 下 PYTHONIOENCODING 会被忽略）。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except (AttributeError, ValueError):
        pass

from pageleases.cli import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
