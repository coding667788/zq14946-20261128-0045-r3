"""pageleases — 本地报表引擎的离线页租约保护检查器（纯模拟状态）。

子模块：
* model   CASE/CERT 文档加载与纯数据结构
* replay  显式事件序列的合法历史重放
* inspect 检查点投影、四态判定、最短因果前缀、可重放扩展
* verify  从原事件复算覆盖、代次、提交与最短性并核对证书
* fence   持久化栅栏的最便宜选点
* cli     命令行入口
"""

__version__ = "1.0.0"

MUST_ACCEPT = "MUST_ACCEPT"
MUST_REJECT = "MUST_REJECT"
AMBIGUOUS = "AMBIGUOUS"
NO_LEGAL = "NO_LEGAL"

VERDICTS = (MUST_ACCEPT, MUST_REJECT, AMBIGUOUS, NO_LEGAL)
