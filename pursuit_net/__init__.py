"""OmniPursuer：一份权重支持 1 到 10 名追捕者、任意多个出口的图上追捕网络。

推理：policy.NetPursuers（部署规则 + 网络出招；lpa 出招用 hybrid.FastVoronoiCore）。
训练：run（全流程），maps（造图）、labels（打标签）、mine（找漏洞）、train（训练）。说明见仓库根目录的 README.md。
"""
