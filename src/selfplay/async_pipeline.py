"""
异步流水线：自对弈生成与训练完全并行

架构:
┌─────────────────────────────────────────────────────────────┐
│                    Main Process (Training)                   │
│  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐         │
│  │  NPU:0 (RL) │  │  Shared Mem │  │  Evaluation │         │
│  │  Training   │  │  Queue      │  │  & Logging  │         │
│  └─────────────┘  └─────────────┘  └─────────────┘         │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│              Worker Processes (8× ONNX + 推演采样)              │
│  ┌──────────┐ ┌──────────┐ ... ┌──────────┐                │
│  │ Worker 1 │ │ Worker 2 │     │ Worker 8 │                │
│  │ ONNX     │ │ ONNX     │     │ ONNX     │                │
│  │ minimax  │ │ minimax  │     │ minimax  │                │
│  └──────────┘ └──────────┘     └──────────┘                │
└─────────────────────────────────────────────────────────────┘

关键设计:
1. 数据流: 共享内存队列（避免 pickle 序列化）
2. 负载均衡: 动态分配（快完成的先处理）
3. 解耦: 生成和训练完全独立，互不阻塞
"""

import sys
import os
import time
import queue
import traceback
import multiprocessing as mp
from multiprocessing import Process, Queue, Value
from typing import Dict, Any, Optional

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import numpy as np

#: A3（2026-11-08）：worker 连续失败 N 局即判定「每局必失败」，回传最后一次
#: traceback 并退出进程（父进程立即抛错而不是等 30 分钟 max_wait）。单次偶发
#: 失败不触发（成功一局即清零）。
_MAX_CONSECUTIVE_FAILURES = 5


class AsyncDataQueue:
    """共享内存数据队列，避免 pickle 序列化开销。"""
    
    def __init__(self, maxsize=100):
        self.queue = Queue(maxsize=maxsize)
        self.stats = {
            'produced': Value('i', 0),
            'consumed': Value('i', 0),
            'errors': Value('i', 0),
        }
        self.closed = False
    
    def put(self, data: Dict[str, Any], timeout: Optional[float] = None):
        """放入数据（带统计）。

        A4（2026-11-08）：旧实现 `put(timeout=0.1)` —— 训练端偶发慢消费
        （长 epoch / swap）时，队列满只计 errors、**整局白扔**：一局生成算力
        与一整批训练数据就这么静默蒸发。新实现带反压：默认阻塞直到有空间
        （put 是生产端的事务，宁可慢不要丢），给 timeout 时超时才计 errors。

        为什么不用 put_nowait：丢弃发生在训练端「暂时消费不动」的场景，此时
        生成端慢下来（反压）正是想要的行为 —— 让 GPU 训练成为节拍器。
        """
        try:
            if timeout is None:
                self.queue.put(data)
            else:
                self.queue.put(data, timeout=timeout)
            with self.stats['produced'].get_lock():
                self.stats['produced'].value += 1
        except queue.Full:
            with self.stats['errors'].get_lock():
                self.stats['errors'].value += 1
            print(f"[async] worker {data.get('gid', '?')} 整局结果因队列满被丢弃"
                  f"（errors={self.stats['errors'].value}）", flush=True)
    
    def get(self, timeout: float = 1.0) -> Optional[Dict[str, Any]]:
        """获取数据（带统计）。"""
        try:
            data = self.queue.get(timeout=timeout)
            with self.stats['consumed'].get_lock():
                self.stats['consumed'].value += 1
            return data
        except queue.Empty:
            return None
    
    def qsize(self) -> int:
        return self.queue.qsize()
    
    def empty(self) -> bool:
        return self.queue.empty()

    def close(self):
        """关闭底层 mp 队列，释放管道/信号量句柄。重复调用安全。

        mp.Queue 只在 close()/join_thread()/gc 时才关管道读端与信号量；每轮迭代
        新建一条流水线却不 close，句柄会随迭代数线性泄漏（长跑训练下表现为
        句柄耗尽 / 管道 fd 堆积）。

        - 幂等：closed 标志让第二次调用直接返回（stop() 可能被重复触及）；
        - 底层队列没有 close()（替身/旧实现）时不抛；
        - 关闭失败只告警不抛：这是收尾路径，不能因为关句柄失败而盖掉真正的
          失败原因、更不能把 workers 列表留在未清空状态。
        """
        if self.closed:
            return
        self.closed = True
        closer = getattr(self.queue, 'close', None)
        if closer is None:
            return
        try:
            closer()
        except Exception as e:
            print(f"[async] 关闭数据队列失败（忽略）: {e}")


class SelfPlayWorker(Process):
    """自对弈工作进程。"""
    
    def __init__(self, worker_id, model_path, onnx_model, args, data_queue, 
                 stop_event, progress_cb=None):
        super().__init__(daemon=True)
        self.worker_id = worker_id
        self.model_path = model_path
        self.onnx_model = onnx_model
        self.args = args
        self.data_queue = data_queue
        self.stop_event = stop_event
        self.progress_cb = progress_cb
        
    def run(self):
        """进程主循环。

        A3（2026-11-08）：旧实现 `except Exception: time.sleep(0.1)` 无限重试 ——
        「每局必失败」的错误（模型加载失败/规则断言/配置错误）会让 worker 永远
        存活、永远不产出，父进程只能靠 1800s max_wait 兜底后报一句「没产出」，
        真因（traceback）被吞。现在：**连续**失败计满 `_MAX_CONSECUTIVE_FAILURES`
        次 → 把最后一次的 traceback 放进 `{'gid','error'}` 回传（父进程
        `_poll_worker_results` 同款语义立即抛 RuntimeError），然后退出进程。
        一次成功对局把计数清零：偶发单局崩溃不许触发判定。
        """
        # 每个进程独立加载模型（绕过 GIL）
        from src.inference import GoAI
        consecutive_failures = 0
        last_error = None
        try:
            if self.onnx_model:
                ai = GoAI(
                    model_path=self.onnx_model,
                    board_size=self.args.board_size,
                    device='cpu',
                    use_amp=False
                )
            else:
                # A5：CPU worker 上 use_amp 无意义（autocast 只在 cuda 生效），
                # 且 worker 应只吃 CPU —— GPU 归主进程训练用（主文件同步改）。
                ai = GoAI(
                    model_path=self.model_path,
                    board_size=self.args.board_size,
                    device='cpu',
                    use_amp=False
                )
        except BaseException:
            # 模型加载失败是「每局必失败」的-root-cause：不进对局循环，直接
            # 回传 traceback 让父进程立即报错（与 _selfplay_worker 同语义）。
            self.data_queue.put({'gid': self.worker_id, 'worker': self.worker_id,
                                 'error': traceback.format_exc()})
            return

        n_actions = self.args.board_size * self.args.board_size + 1
        max_moves = self.args.max_moves or 3 * self.args.board_size * self.args.board_size

        game_id = self.worker_id
        # B4（2026-11-08）：模型热更新 —— 每局开始前检查权重文件 mtime，变化则
        # 重新加载 ai。收益：worker 不再用 iter 开头冻结的旧权重下整轮对局
        # （off-policy 的主要来源，main 里已有 _ppo_async_warned 告警），且此
        # 改动不动流水线生命周期（stop/start 重建语义由 lifecycle 测试钉死）。
        # 注意：重载不成功（文件半写）时退回旧模型继续，不中断流水线。
        _cur_mtime = None
        if self.model_path and os.path.exists(self.model_path):
            try:
                _cur_mtime = os.path.getmtime(self.model_path)
            except OSError:
                _cur_mtime = None

        while not self.stop_event.is_set():
            # B4：每局开始前查 mtime —— 权重文件被主进程覆盖过就热重载。
            if self.model_path and _cur_mtime is not None:
                try:
                    _new_mtime = os.path.getmtime(self.model_path)
                except OSError:
                    _new_mtime = _cur_mtime
                if _new_mtime != _cur_mtime:
                    _cur_mtime = _new_mtime
                    try:
                        from src.inference import GoAI as _GoAI
                        new_ai = _GoAI(model_path=self.model_path,
                                       board_size=self.args.board_size,
                                       device='cpu', use_amp=False)
                        ai = new_ai
                        print(f"[async] worker {self.worker_id} 已热重载新权重",
                              flush=True)
                    except Exception as e:
                        print(f"[async] worker {self.worker_id} 热重载失败"
                              f"（继续用旧权重）: {e}", flush=True)
            try:
                # 运行一局自对弈
                game_data, score = self._play_one_game(
                    ai, n_actions, max_moves
                )

                # 放入队列
                self.data_queue.put({
                    'gid': game_id,
                    'data': game_data,
                    'score': score,
                    'worker': self.worker_id,
                    'timestamp': time.time()
                })

                # 进度回调
                if self.progress_cb:
                    self.progress_cb(self.worker_id, game_data, score)
                game_id += 1
                consecutive_failures = 0
            except Exception as e:
                # 进程内异常不立即崩溃，但**连续失败计数**（A3）
                consecutive_failures += 1
                last_error = traceback.format_exc()
                if consecutive_failures >= _MAX_CONSECUTIVE_FAILURES:
                    print(f"[async] worker {self.worker_id} 连续 "
                          f"{consecutive_failures} 局失败，回传错误并退出：\n"
                          f"{last_error}", flush=True)
                    self.data_queue.put({'gid': self.worker_id,
                                         'worker': self.worker_id,
                                         'error': last_error})
                    return
                time.sleep(0.1)
    
    def _play_one_game(self, ai, n_actions, max_moves):
        """运行一局自对弈（**无 MCTS**：N 步 minimax 推演采样）。

        行契约与 `selfplay_train.self_play_game` **逐项一致**（2026-09-30 去 MCTS
        后的 8 元组）：(planes, action, logp_old, to_play, mc, v_collect, mask,
        logq)。两条采集路径的契约必须一模一样 —— 不一致就是「异步与串行跑出
        不同的对局/不同的 buffer 布局」，且症状是静默的。
        """
        from src.game.go_rules import GoBoard
        from src.search.policy_sampler import sample_move

        board = GoBoard(self.args.board_size)
        hists = [[-1, -1, -3], [-1, -1, -3]]
        passes = 0
        mc = 0
        path_moves = []
        data = []

        while passes < 2 and mc < max_moves:
            to_play = board.current_player
            legal = board.get_legal_moves()

            if not legal.any():
                board.play(-1)
                path_moves.append(-1)
                passes += 1
                mc += 1
                continue

            # 走子器一次给出 planes / 行为分布 q / 根估值 / 根 policy π，
            # planes 与推演**共用同一次**特征计算（不再像改造前那样算两遍）。
            # B2：温度视界 / 开局多样性 / mix 课程三参数与串行路径同源 ——
            # 都从 `_selfplay_kwargs` 的解析口径取，避免并行与串行跑出不同对局。
            from src.selfplay.config import _resolve_mix_end, _resolve_temp_moves
            s = sample_move(
                ai, board, hists[0], hists[1], to_play,
                topk=getattr(self.args, 'lookahead_topk', 12),
                width=getattr(self.args, 'lookahead_width', 4),
                depth=getattr(self.args, 'lookahead_depth', 2),
                lookahead_temp=getattr(self.args, 'lookahead_temp', 0.2),
                mix=getattr(self.args, 'lookahead_mix', 0.1),
                mc=mc,
                temp_init=getattr(self.args, 'temperature', 1.0),
                temp_end=getattr(self.args, 'temp_end', 0.1),
                progress_moves=_resolve_temp_moves(self.args,
                                                   self.args.board_size),
                root_noise=float(getattr(self.args, 'root_noise', 0.0)),
                mix_end=_resolve_mix_end(self.args))
            mv = s.action
            mask = s.mask
            pmv = -1 if mv == n_actions - 1 else mv

            success = board.play(pmv)
            if not success:
                board.play(-1)
                pmv = -1

            # 实际走的着法才是行为策略「执行」的动作：play 拒绝回退 pass 时，
            # logq 取 **q(pass)**、logp_old 取 **π(pass)**（混用会让 B2 的
            # 重要性权重悄悄退化成 1）。
            action = n_actions - 1 if pmv < 0 else pmv
            if action != mv:
                q_act = float(s.probs[action])
                pi_act = float(s.policy[action])
                logq = float(np.log(q_act)) if q_act > 0 else 0.0
                logp_old = float(np.log(pi_act)) if pi_act > 0 else 0.0
            else:
                logq, logp_old = s.logq, s.logp_old
            data.append((s.planes, int(action), logp_old, to_play, mc,
                         float(s.value), mask, logq))

            path_moves.append(pmv)
            h = hists[0] if to_play == 1 else hists[1]
            h.pop(0)
            h.append(pmv)

            if pmv >= 0:
                passes = 0
            else:
                passes += 1
            mc += 1

        return data, board.score()


class AsyncSelfPlayPipeline:
    """异步自对弈流水线。
    
    架构:
    - N 个 Worker 进程并行生成游戏
    - 1 个主进程负责训练
    - 共享队列传递数据
    - 动态负载均衡
    """
    
    def __init__(self, args, model_path=None, onnx_model=None, progress_cb=None):
        self.args = args
        self.model_path = model_path
        self.onnx_model = onnx_model
        self.progress_cb = progress_cb
        
        self.data_queue = AsyncDataQueue(maxsize=args.result_queue_max)
        self.stop_event = mp.Event()
        self.workers = []
        self.total_games = 0
        self.buffer = []
        
    def start(self):
        """启动所有 Worker 进程。"""
        n_workers = self.args.parallel_games
        
        for i in range(n_workers):
            worker = SelfPlayWorker(
                worker_id=i,
                model_path=self.model_path,
                onnx_model=self.onnx_model,
                args=self.args,
                data_queue=self.data_queue,
                stop_event=self.stop_event,
                progress_cb=self.progress_cb
            )
            worker.start()
            self.workers.append(worker)
        
        print(f"[async] 启动 {n_workers} 个自对弈 Worker")
    
    def stop(self):
        """停止所有 Worker 并收尾（幂等）。

        收尾三件事，缺一不可：
        1. `join(timeout=5.0)` 之后仍 `is_alive()` 的是**拖尾 worker** ——
           `stop_event` 只在每局之间被检查（run() 的 while），正在下长对局的
           worker 会活过 stop。只 join 就返回等于「打印已停止但进程还在」；
           它们绝不会再 put，所以 terminate 掉没有数据损失。
        2. `data_queue.close()` 释放 mp.Queue 的管道/信号量句柄（每轮迭代一条
           流水线，不关就线性泄漏）。
        3. 清空 `self.workers`：stop() 可被重复触及（幂等），留着已 join 过的
           worker 会二次 join；`start()` 也只 append，不清空 —— 复用同一个对象
           叠加进程是调用方的责任（selfplay 侧靠重建流水线对象规避）。
        """
        if not self.workers and self.data_queue.closed:
            return                      # 已 stop 过（workers 已空 + 队列已关）

        self.stop_event.set()
        stragglers = []
        for w in self.workers:
            w.join(timeout=5.0)
            if w.is_alive():
                stragglers.append(w)
        for w in stragglers:
            w.terminate()
            w.join(timeout=5.0)

        survivors = [w for w in stragglers if w.is_alive()]
        self.data_queue.close()
        self.workers.clear()
        if survivors:
            print(f"[async] 警告：{len(survivors)} 个 Worker 在 terminate() 后仍存活"
                  f"（pid={[getattr(w, 'pid', '?') for w in survivors]}）")
        print("[async] 所有 Worker 已停止")
    
    def collect_buffer(self, max_samples=None):
        """从队列收集数据，填充 buffer。"""
        collected = 0
        while not self.data_queue.empty():
            item = self.data_queue.get(timeout=0.1)
            if item is None:
                break
            
            game_data = item['data']
            score = item['score']
            
            # 处理数据
            bs = self.args.board_size
            n_actions = bs * bs + 1
            self._process_game_data(game_data, score, bs, n_actions)
            
            collected += 1
            self.total_games += 1
        
        # 限制 buffer 大小
        if max_samples and len(self.buffer) > max_samples:
            self.buffer = self.buffer[-max_samples:]
        
        return collected
    
    def _process_game_data(self, game_data, score, bs, n_actions):
        """处理一局游戏数据（P3-C：唯一实现委托 selfplay_train._process_game_data）。

        行契约 8 元组 / buffer 契约 7 元组见该函数 docstring。此前这里是手抄
        副本，会与主实现静默分叉（buffer 布局一变就 KeyError/错位）——委托共享。
        """
        from scripts.selfplay_train import _process_game_data as _shared_process
        _shared_process(game_data, score, bs, n_actions, self.buffer, self.args)
    
    def get_batch(self, batch_size):
        """获取一个训练 batch：(planes, action, z)（P3-C：pi_t 已随 PPO 移除）。"""
        if len(self.buffer) < batch_size:
            return None
        
        idx = np.random.randint(0, len(self.buffer), size=batch_size)
        batch = [self.buffer[i] for i in idx]
        
        planes = np.stack([b[0] for b in batch])
        action = np.stack([b[1] for b in batch])
        z = np.stack([b[3] for b in batch])
        
        return planes, action, z
    
    def get_stats(self):
        """获取统计信息。"""
        return {
            'total_games': self.total_games,
            'buffer_size': len(self.buffer),
            'queue_size': self.data_queue.qsize(),
            'produced': self.data_queue.stats['produced'].value,
            'consumed': self.data_queue.stats['consumed'].value,
            'errors': self.data_queue.stats['errors'].value,
        }


if __name__ == "__main__":
    # 测试代码
    import argparse
    
    ap = argparse.ArgumentParser()
    ap.add_argument("--parallel-games", type=int, default=4)
    ap.add_argument("--mcts-threads", type=int, default=2)
    ap.add_argument("--onnx-model", type=str, default=None)
    ap.add_argument("--sims", type=int, default=64)
    ap.add_argument("--board-size", type=int, default=9)
    args = ap.parse_args()
    
    print("Testing async pipeline...")
    pipeline = AsyncSelfPlayPipeline(args, onnx_model=args.onnx_model)
    pipeline.start()
    
    time.sleep(5)
    
    stats = pipeline.get_stats()
    print(f"Stats: {stats}")
    
    pipeline.stop()
    print("Test completed!")
