# rime_hpo.py
# -*- coding: utf-8 -*-
import copy
import math
import random
import numpy as np
from dataclasses import dataclass
from typing import Any, Dict, Tuple, List, Callable, Union

SpaceValue = Union[Tuple[float, float], List[Any]]

@dataclass
class RimeBounds:
    """
    space:
      - 连续变量: (low, high)  -> float
      - 离散变量: [v1, v2, ...] -> 从列表采样
    """
    space: Dict[str, SpaceValue]

    def sample_one(self, rng: random.Random) -> Dict[str, Any]:
        hp = {}
        for k, spec in self.space.items():
            if isinstance(spec, tuple) and len(spec) == 2:
                lo, hi = float(spec[0]), float(spec[1])
                hp[k] = lo + (hi - lo) * rng.random()
            elif isinstance(spec, list):
                hp[k] = rng.choice(spec)
            else:
                raise TypeError(f"Unsupported space spec for {k}: {spec}")
        return hp

    def clip_one(self, hp: Dict[str, Any]) -> Dict[str, Any]:
        out = {}
        for k, spec in self.space.items():
            v = hp[k]
            if isinstance(spec, tuple) and len(spec) == 2:
                lo, hi = float(spec[0]), float(spec[1])
                vv = float(v)
                vv = lo if vv < lo else vv
                vv = hi if vv > hi else vv
                out[k] = vv
            elif isinstance(spec, list):
                # 若离散值不在列表中，则随机回到合法集合（避免非法）
                if v in spec:
                    out[k] = v
                else:
                    out[k] = spec[0]
            else:
                raise TypeError(f"Unsupported space spec for {k}: {spec}")
        return out


class RimeHPO:
    """
    一个实用的 RIME 风格启发式超参搜索器（面向“黑盒 evaluator(hp)->fitness”）。
    - coalesce: 向当前全局最优聚合（收敛）
    - disperse: 随机扰动扩散（探索）
    - freeze_ratio: 保留部分维度不变（避免过度抖动）
    """

    def __init__(
        self,
        bounds: RimeBounds,
        pop_size: int = 6,
        iters: int = 6,
        coalesce: float = 0.85,
        disperse: float = 0.25,
        freeze_ratio: float = 0.2,
        seed: int = 42,
    ):
        assert pop_size >= 2
        assert iters >= 1
        self.bounds = bounds
        self.pop_size = int(pop_size)
        self.iters = int(iters)
        self.coalesce = float(coalesce)
        self.disperse = float(disperse)
        self.freeze_ratio = float(freeze_ratio)
        self.rng = random.Random(seed)

        # 为连续变量准备一个稳定的噪声尺度（按区间长度比例）
        self._cont_keys = []
        self._cont_scale = {}
        for k, spec in self.bounds.space.items():
            if isinstance(spec, tuple) and len(spec) == 2:
                self._cont_keys.append(k)
                lo, hi = float(spec[0]), float(spec[1])
                self._cont_scale[k] = (hi - lo) * 0.15  # 噪声强度：区间的 15%

        self._keys = list(self.bounds.space.keys())

    def _mutate(self, x: Dict[str, Any], best: Dict[str, Any]) -> Dict[str, Any]:
        """
        RIME 核心：coalesce toward best + disperse noise
        离散维：以一定概率向 best 或随机跳转
        连续维：x' = x + a*(best-x) + noise
        """
        y = copy.deepcopy(x)

        # 冻结一些维度
        n_freeze = int(math.floor(len(self._keys) * self.freeze_ratio))
        freeze_keys = set(self.rng.sample(self._keys, k=n_freeze)) if n_freeze > 0 else set()

        for k in self._keys:
            if k in freeze_keys:
                continue

            spec = self.bounds.space[k]

            # 连续
            if isinstance(spec, tuple) and len(spec) == 2:
                a = self.coalesce * self.rng.random()
                noise = self.rng.gauss(0.0, self._cont_scale.get(k, 0.1)) * self.disperse
                y[k] = float(x[k]) + a * (float(best[k]) - float(x[k])) + noise

            # 离散
            elif isinstance(spec, list):
                # 70% 朝 best 靠拢，30% 随机探索
                if self.rng.random() < 0.7:
                    y[k] = best[k]
                else:
                    y[k] = self.rng.choice(spec)
            else:
                raise TypeError(f"Unsupported spec: {k}={spec}")

        return self.bounds.clip_one(y)

    def optimize(
        self,
        evaluator: Callable[[Dict[str, Any]], float],
        verbose: bool = True
    ):
        # 初始化种群
        pop = [self.bounds.sample_one(self.rng) for _ in range(self.pop_size)]
        fitness = []

        if verbose:
            print(f"[RIME] init pop={self.pop_size}, iters={self.iters}")

        # 初代评估
        for i, hp in enumerate(pop):
            f = float(evaluator(hp))
            fitness.append(f)
            if verbose:
                print(f"[RIME][Init] {i+1:02d}/{self.pop_size} fitness={f:.6f} hp={hp}")

        best_idx = int(np.argmin(np.array(fitness)))
        best_hp = copy.deepcopy(pop[best_idx])
        best_fit = float(fitness[best_idx])

        # 迭代
        history = []
        history.append((0, best_fit, copy.deepcopy(best_hp)))

        for it in range(1, self.iters + 1):
            new_pop = []
            new_fit = []

            for i in range(self.pop_size):
                cand = self._mutate(pop[i], best_hp)
                f = float(evaluator(cand))

                # 精英保留：若变差则保留原个体（稳定）
                if f <= fitness[i]:
                    new_pop.append(cand)
                    new_fit.append(f)
                else:
                    new_pop.append(pop[i])
                    new_fit.append(fitness[i])

                if verbose:
                    print(f"[RIME][Iter {it:02d}] {i+1:02d}/{self.pop_size} "
                          f"fit={new_fit[-1]:.6f} best={best_fit:.6f}")

            pop, fitness = new_pop, new_fit
            cur_best_idx = int(np.argmin(np.array(fitness)))
            cur_best_fit = float(fitness[cur_best_idx])

            if cur_best_fit < best_fit:
                best_fit = cur_best_fit
                best_hp = copy.deepcopy(pop[cur_best_idx])

            history.append((it, best_fit, copy.deepcopy(best_hp)))

        return best_hp, best_fit, history
