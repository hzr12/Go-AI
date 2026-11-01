"""src.game.go —— ``src/game/go_rules.py`` 的内部分层实现（P1-2 拆分）。

外部入口仍是 facade ``src.game.go_rules``（逐名显式 re-export，既有消费方零改动）。
分层：coords(对称变换) / zobrist(Zobrist 表) / features(特征平面) / rules(行棋规则)
/ actions(动作编解码) / groups(棋块维护) / hashing(哈希与重复判定) / scoring(数目)
/ board(GoBoard 组装)。包内模块间显式 import；feature-plane 的 monkeypatch seam
kernel（``_neighbor_all`` 等）仍住在 facade，见 go/features.py 模块 docstring。
"""
