"""项目组设计的算法。

* :class:`VoronoiGamePursuers`：Voronoi 博弈追捕（封堵方案 + 一步矩阵博弈），团队算法，不需要训练。
  需要 numpy 和 scipy；场景文件里写 ``"policy": "voronoi_game"``。说明见 voronoi_game.py。
* :class:`CertifiedPursuers`：给任一追捕方（例如 EPG 网络）加必胜证书，局面一有封堵方案就锁定它照着走。需要 numpy。

本包可以在不装可选依赖时 import，用到具体算法时才检查依赖。
"""

from .certified import CertifiedPursuers
from .voronoi_game import VoronoiGamePursuers

__all__ = ["CertifiedPursuers", "VoronoiGamePursuers"]
