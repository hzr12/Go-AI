# -*- coding: utf-8 -*-
"""Go-AI WebUI 包（issue #1 P4-2 从 scripts/webui.py 拆出）。

- engine: Session（单局对弈状态机）+ PASS 常量
- pages:  HTML_PAGE（内嵌单页前端）
- server: build_handler（http.server 路由装配）

CLI 装配层（build_parser / main）保留在 ``scripts/webui.py`` —— 测试以源码
AST 钉住 main() 的装配结构（test_webui_model_loading / test_webui_main_starts /
test_webui_engine_backend）。旧导入路径 ``from scripts.webui import Session /
HTML_PAGE / build_parser`` 继续可用：壳文件 re-export 本包公开名。
"""
from .engine import PASS, Session
from .pages import HTML_PAGE
from .server import build_handler

__all__ = ["HTML_PAGE", "PASS", "Session", "build_handler"]
