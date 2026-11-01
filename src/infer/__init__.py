"""src.infer —— ``src/inference.py`` 的内部分层实现（P2-2 拆分）。

外部入口仍是 facade ``src.inference``（逐名显式 re-export，消费方零改动）。
分层：builders(通道数→网络构建器注册表) / core(GoAI 主类 + main CLI)。
包内模块间显式 import；builders 的默认 22 通道注册在 import 时执行。
"""
