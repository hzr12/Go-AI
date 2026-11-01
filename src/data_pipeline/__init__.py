# -*- coding: utf-8 -*-
"""数据管线工具层：散列 join 与官方 stdata 交叉校验。

- ``join``：位置散列与 KataGo 标签的 join 工具（自 scripts/ 库化迁入）。
- ``crosscheck``：与官方 KataGo stdata 的逐通道交叉校验器（自 scripts/ 库化
  迁入），命令行入口用 ``python -m src.data_pipeline.crosscheck ...`` 调用。
"""
