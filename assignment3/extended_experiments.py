"""Assignment 3 extensions. Run from the repository root with glucose_env on PYTHONPATH."""
from collections import Counter
from pathlib import Path
import json
import math
import random

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from glucose_env import GlucoseEnv, collect_random_episodes
from assignment3.model_based import ModelBasedAgent

STATES = [f'B{i}' for i in range(1, 10)]
ACTIONS = ['w', 'g', 'i1', 'i2']
OUT = Path(__file__).resolve().parent / 'extended_results'
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class ExtendedQ:
    """Independent tabular Q-learning implementation for extensions."""
    def __init__(self, dynamic=False, seed=0):
        self.q = {s: {a: 0.0 for a in ACTIONS} for s in STATES}
        self.counts = Counter()
        self.dynamic = dynamic
        self.rng = random.Random(seed)

    def policy(self, state):
        return max(ACTIONS, key=lambda a: self.q[state][a])

    def choose(self, state, epsilon=0.0, beta=None):
        if beta is not None:
            return max(ACTIONS, key=lambda a: self.q[state][a] + beta / math.sqrt(self.counts[state, a] + 1))
        return self.rng.choice(ACTIONS) if self.rng.random() < epsilon else self.policy(state)

    def update(self, s, a, reward, ns, done):
        self.counts[s, a] += 1
        alpha = 1.0 / self.counts[s, a] if self.dynamic else 0.5
        target = reward if done else reward + 0.9 * max(self.q[ns].values())
        self.q[s][a] += alpha * (target - self.q[s][a])

    def learn(self, episodes):
        for episode in episodes:
            for s, a, r, ns, done in episode:
                self.update(s, a, r, ns, done)


def evaluate(policy):
    returns, steps, b3, b1 = [], 0, 0, 0
    for i in range(500):
        env = GlucoseEnv(seed=100000 + i)
        state, total = env.reset(), 0.0
        while True:
            state, reward, done, _ = env.step(policy(state))
            total += reward
            steps += 1
            b3 += state == 'B3'
            if done:
                b1 += state == 'B1'
                break
        returns.append(total)
    return {'平均回报': float(np.mean(returns)), 'B3比例': b3 / steps,
            'B1终止率': b1 / 500}


def train_online(mode, beta=None):
    curves, metrics = [], []
    for seed in range(5):
        agent = ExtendedQ(seed=200000 + seed)
        returns = []
        for ep in range(1000):
            env = GlucoseEnv(seed=300000 + seed * 10000 + ep)
            state, total = env.reset(), 0.0
            if mode == 'fixed':
                epsilon = 0.3
            elif mode == 'exponential':
                epsilon = max(0.05, 0.3 * 0.995 ** ep)
            elif mode == 'linear':
                epsilon = max(0.05, 0.3 - 0.25 * ep / 358)
            else:
                epsilon = 0.0
            while True:
                action = agent.choose(state, epsilon, beta if mode == 'ucb' else None)
                ns, reward, done, _ = env.step(action)
                agent.update(state, action, reward, ns, done)
                total += reward
                state = ns
                if done:
                    break
            returns.append(total)
        curves.append(np.convolve(returns, np.ones(50) / 50, mode='valid'))
        metrics.append(evaluate(agent.policy))
    return np.asarray(curves), {key: float(np.mean([m[key] for m in metrics])) for key in metrics[0]}, metrics


def draw_metrics(axs, labels, sets):
    x = np.asarray([int(label) for label in labels])
    for ax, metric in zip(axs, ('平均回报', 'B3比例', 'B1终止率')):
        series = [[row[metric] for row in values] for values in sets.values()]
        overlap = all(np.array_equal(series[0], other) for other in series[1:])
        for j, ((name, _), y) in enumerate(zip(sets.items(), series)):
            ax.plot(x, y, marker=('o', 'x')[j], linestyle=('-', '--')[j],
                    markersize=7, linewidth=2, label=name)
            if not overlap or j == 0:
                for xi, yi in zip(x, y):
                    offset = 9 if overlap or j == 0 else -15
                    ax.annotate(f'{yi:.2f}' if metric == '平均回报' else f'{yi:.2%}',
                                (xi, yi), xytext=(0, offset), textcoords='offset points',
                                ha='center', fontsize=8)
        if overlap:
            ax.text(.5, .83, '结果完全重合', transform=ax.transAxes, ha='center', fontsize=10)
        if metric == 'B1终止率':
            ax.axhline(0, color='gray', linewidth=1, zorder=0)
            if all(all(value == 0 for value in y) for y in series):
                ax.text(.5, .69, '全部为 0', transform=ax.transAxes, ha='center', fontsize=10)
        ax.set_xticks(x)
        ax.set_xlabel('训练回合数')
        ax.set_ylabel(metric)
        if metric != '平均回报':
            ax.set_ylim(-0.06, 1.08)
        else:
            ax.margins(y=.4)
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -0.23), fontsize=8)


def draw_online(curves, name):
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, values in curves.items():
        mean, std = values.mean(axis=0), values.std(axis=0)
        x = np.arange(50, 1001)
        ax.plot(x, mean, label=label)
        ax.fill_between(x, mean-std, mean+std, alpha=.16)
    ax.set(title=name, xlabel='训练回合数', ylabel='50回合平均无折扣回报')
    ax.legend(title='五种子均值；阴影为标准差')
    fig.tight_layout()
    return fig


def main():
    OUT.mkdir(exist_ok=True)
    data = collect_random_episodes(2000, seed=2026)
    model_metrics, q_metrics, dynamic_metrics = [], [], []
    for n in (500, 1000, 2000):
        model = ModelBasedAgent(STATES, ACTIONS)
        model.learn_model(data[:n]); model.run_value_iteration()
        model_metrics.append(evaluate(model.get_policy))
        fixed = ExtendedQ(); fixed.learn(data[:n]); q_metrics.append(evaluate(fixed.policy))
        dyn = ExtendedQ(dynamic=True); dyn.learn(data[:n]); dynamic_metrics.append(evaluate(dyn.policy))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    draw_metrics(axes, ['500', '1000', '2000'], {'Model-Based': model_metrics, 'Q-Learning': q_metrics})
    fig.suptitle('数据量消融：统一评估种子')
    fig.tight_layout(); fig.savefig(OUT / 'data_ablation.png', dpi=160); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    draw_metrics(axes, ['500', '1000', '2000'], {'固定学习率 0.5': q_metrics, '递减学习率 1/N(s,a)': dynamic_metrics})
    fig.suptitle('离线学习率比较：固定0.5与1/N(s,a)')
    fig.tight_layout(); fig.savefig(OUT / 'learning_rate.png', dpi=160); plt.close(fig)

    exploration_curves, exploration_metrics, exploration_seeds = {}, {}, {}
    for label, mode in [('固定探索率', 'fixed'), ('指数衰减', 'exponential'), ('线性衰减', 'linear')]:
        curve, metric, seed_metrics = train_online(mode)
        exploration_curves[label] = curve; exploration_metrics[label] = metric; exploration_seeds[label] = seed_metrics
    fig = draw_online(exploration_curves, '探索率策略比较')
    fig.savefig(OUT / 'exploration.png', dpi=160); plt.close(fig)
    ucb_curves, ucb_metrics, ucb_seeds = {}, {}, {}
    for beta in (0.0, 1.0, 2.0):
        label = f'β={beta:g}'
        curve, metric, seed_metrics = train_online('ucb', beta)
        ucb_curves[label] = curve; ucb_metrics[label] = metric; ucb_seeds[label] = seed_metrics
    fig = draw_online(ucb_curves, '计数奖励探索：不同探索强度')
    fig.savefig(OUT / 'ucb.png', dpi=160); plt.close(fig)
    def final(curves):
        return {name: {'末窗口均值': float(arr[:, -1].mean()), '末窗口标准差': float(arr[:, -1].std())}
                for name, arr in curves.items()}
    summary = {'设置': {'离线数据种子': 2026, '评估种子': '100000–100499', '评估轨迹数': 500,
                      '在线种子数': 5, '在线训练回合': 1000, '窗口': 50,
                      '学习率': '默认0.5；递减组为1/N(s,a)', '折扣': 0.9,
                      '线性衰减': 'max(0.05, 0.3-0.25*episode/358)，episode从0计',
                      'UCB': 'Q(s,a)+β/sqrt(N(s,a)+1)，β=0,1,2；平局按动作顺序',
                      '在线评估': '每个训练种子最终贪心策略，统一500个环境种子；表中指标为5个训练种子的平均',
                      'B3比例': '评估时动作后进入B3的总步数/总步数', 'B1终止率': '评估时进入B1的轨迹数/500',
                      '探索曲线': '在线训练每回合无折扣回报，50回合滑动均值后取五种子均值与标准差'},
               '数据量消融': {'模型学习': dict(zip(('500','1000','2000'), model_metrics)),
                            'Q学习': dict(zip(('500','1000','2000'), q_metrics))},
               '学习率消融': {'固定0.5': dict(zip(('500','1000','2000'), q_metrics)),
                            '递减1/N': dict(zip(('500','1000','2000'), dynamic_metrics))},
               '探索率策略': {'最终贪心策略评估均值': exploration_metrics, '各种子评估': exploration_seeds,
                           '训练末窗口': final(exploration_curves)},
               'UCB探索': {'最终贪心策略评估均值': ucb_metrics, '各种子评估': ucb_seeds,
                         '训练末窗口': final(ucb_curves)}}
    (OUT / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
