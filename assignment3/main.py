"""Reproduce Assignment 3 experiments; run from the directory above assignment3."""
from collections import Counter
from pathlib import Path
import random
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from glucose_env import GlucoseEnv, collect_random_episodes
from assignment3.model_based import ModelBasedAgent
from assignment3.q_learning import QLearningAgent

STATES = [f'B{i}' for i in range(1, 10)]
ACTIONS = ['w', 'g', 'i1', 'i2']
OUT = Path(__file__).resolve().parent
FIG = OUT / 'figures'

def evaluate(agent):
    returns, steps, b3, failures = [], 0, 0, 0
    for i in range(500):
        env = GlucoseEnv(seed=100000 + i)
        state = env.reset()
        total = 0.0
        while True:
            state, reward, done, _ = env.step(agent.get_policy(state))
            total += reward
            steps += 1
            b3 += state == 'B3'
            if done:
                failures += state == 'B1'
                break
        returns.append(total)
    return np.mean(returns), b3 / steps, failures / 500

def online(decay):
    curves = []
    for seed in range(5):
        agent = QLearningAgent(STATES, ACTIONS, seed=200000 + seed)
        rewards = []
        for ep in range(1000):
            env = GlucoseEnv(seed=300000 + seed * 10000 + ep)
            state = env.reset()
            total = 0.0
            while True:
                action = agent.select_action(state)
                ns, reward, done, _ = env.step(action)
                agent.update(state, action, reward, ns, done)
                total += reward
                state = ns
                if done:
                    break
            rewards.append(total)
            if decay:
                agent.decay_epsilon()
        curves.append(np.convolve(rewards, np.ones(50) / 50, mode='valid'))
    return np.array(curves)

def main():
    FIG.mkdir(exist_ok=True)
    episodes = collect_random_episodes(2000, seed=2026)
    counts = Counter((s, a) for episode in episodes for s, a, _, _, _ in episode)
    xs = np.arange(36)
    plt.figure(figsize=(13, 4))
    plt.bar(xs, [counts[s, a] for s in STATES for a in ACTIONS])
    plt.xticks(xs, [f'{s}/{a}' for s in STATES for a in ACTIONS], rotation=90)
    plt.ylabel('Transitions'); plt.tight_layout(); plt.savefig(FIG / 'visits.png', dpi=160); plt.close()
    models, metrics = {}, {}
    for n in (500, 1000, 2000):
        model = ModelBasedAgent(STATES, ACTIONS)
        model.learn_model(episodes[:n]); model.run_value_iteration()
        models[n] = model; metrics[f'Model {n}'] = evaluate(model)
    q = QLearningAgent(STATES, ACTIONS); q.learn(episodes)
    metrics['Q 2000'] = evaluate(q)
    curves = {label: online(decay) for label, decay in [('Fixed', False), ('Decay', True)]}
    plt.figure(figsize=(9, 5))
    for label, arr in curves.items():
        mean, std = arr.mean(axis=0), arr.std(axis=0)
        x = np.arange(50, 1001)
        plt.plot(x, mean, label=label); plt.fill_between(x, mean-std, mean+std, alpha=.16)
    plt.xlabel('Episode'); plt.ylabel('Undiscounted return (50-episode rolling mean)')
    plt.legend(); plt.tight_layout(); plt.savefig(FIG / 'online.png', dpi=160); plt.close()
    model = models[2000]
    lines = ['# 血糖调控智能体实验报告', '', '## 设计与实验口径', '', '统一数据由课程采集器以种子 2026 生成 2000 条随机策略轨迹，两个离线算法共用且 Q 按原始顺序逐条更新。模型消融使用同一数据的前缀。算法只使用经验五元组；未调用强化学习或规划库。', '', '模型用计数估计转移、奖励样本均值；未访问组合使用均匀转移和零奖励，避免无数据时人为偏向某个状态。价值迭代同步更新；P 和 R 使用全部经验，另按 (s,a,s′) 统计未终止转移的联合频率，仅对这些转移累加未来价值。环境在进入 B1 或第 200 步返回 done，均不传播未来价值；初始 B1 仍可选动作。未访问组合缺少终止证据，除讲义规定的均匀 P 和零 R 外，自行采用均匀的未终止转移先验。Q 更新同样对所有 done 不引导。', '', '每个策略用相同的 500 个环境种子（100000–100499）评估。每条回报为无折扣奖励之和；B3 比例为所有执行步骤中转移后处于 B3 的次数除以总步骤数；终止率为最终进入 B1 的轨迹数除以 500，200 步截断不计为 B1 终止。初始状态不计入 B3 分母；初始 B1 仍执行动作。相同种子使初始随机条件可比，策略导致轨迹不同，不能保证后续随机事件逐步配对。', '', '## 模型结果', '', '![访问次数](figures/visits.png)', '', '访问次数显示随机采样覆盖不均。最少的五个组合：' + '、'.join(f'{s}/{a}: {counts[s,a]}' for s,a in sorted(((s,a) for s in STATES for a in ACTIONS), key=lambda x: counts[x])[:5]) + '。稀疏组合的模型估计不稳定。', '', '|状态|策略|价值|', '|---|---|---:|']
    for s in STATES: lines.append(f'|{s}|{model.get_policy(s)}|{model.get_value(s):.3f}|')
    lines += ['', '## Q-Learning 结果', '', '|状态|' + '|'.join(ACTIONS) + '|贪心策略|', '|---|' + '|'.join(['---:']*4) + '|---|']
    for s in STATES: lines.append('|'+s+'|'+'|'.join(f'{q.get_q_value(s,a):.3f}' for a in ACTIONS)+'|'+q.get_policy(s)+'|')
    lines += ['', 'Q 初值为零，学习率 0.5，折扣 0.9；终止转移的目标仅为即时奖励。', '', '## 评估与消融', '', '|方法|平均回报|B3 时间比例|B1 终止率|', '|---|---:|---:|---:|']
    for name, (ret, frac, term) in metrics.items(): lines.append(f'|{name}|{ret:.2f}|{frac:.2%}|{term:.2%}|')
    same = sum(model.get_policy(s)==q.get_policy(s) for s in STATES[1:])
    diff = next((s for s in STATES[1:] if model.get_policy(s)!=q.get_policy(s)), None)
    supplemental = None
    if diff is None:
        extra = collect_random_episodes(2000, seed=2027)
        extra_model = ModelBasedAgent(STATES, ACTIONS)
        extra_model.learn_model(extra); extra_model.run_value_iteration()
        extra_q = QLearningAgent(STATES, ACTIONS); extra_q.learn(extra)
        extra_diff = next((s for s in STATES[1:] if extra_model.get_policy(s) != extra_q.get_policy(s)), None)
        if extra_diff:
            supplemental = (extra_diff, extra_model.get_policy(extra_diff), extra_q.get_policy(extra_diff))
    lines += ['', f'非终止状态 B2–B9 的策略一致率为 {same}/8 = {same/8:.1%}。模型在样本不足时的估计误差会传播至规划；Q 的固定学习率和单次顺序扫描则使结果受近期样本及价值传播速度影响。性能差异还受固定学习率、数据顺序和评估随机性的影响，不能全部归因于样本效率。', '', f'例如 B4：模型选择 {model.get_policy("B4")}，Q 选择 {q.get_policy("B4")}；选择反映了数据中即时奖励、后续价值和动作风险的综合估计，而不是仅由血糖区间决定。', '', '## 在线探索', '', '![在线探索曲线](figures/online.png)', '', '每种设置使用 5 个种子、各 1000 条在线轨迹；每条轨迹结束后衰减一次 epsilon，固定组恒为 0.3，衰减组从 0.3 乘 0.995，最低 0.05。曲线为每个种子的 50 episode 滑动平均，再画五种子的均值；阴影为种子间一个标准差。环境与动作随机流分别设种子，两组配对使用相同环境种子。', '', f'最后一个窗口的五种子平均回报：固定 {curves["Fixed"][:,-1].mean():.2f}，衰减 {curves["Decay"][:,-1].mean():.2f}。探索可能带来即时回报损失（regret），但也可能改善后续估计；此处的轨迹回报并非严格计算最优策略的累计 regret，差异亦受随机波动影响。', '', '## 收敛与反思', '', '经典收敛要求状态动作对充分访问、学习率满足随机逼近条件，以及折扣因子小于 1 且奖励有界。本实验 gamma=0.9、奖励有界，但有限随机数据并不保证充分访问，固定 alpha=0.5 也不满足通常的学习率衰减条件，因此不能声称理论收敛。', '', '模型方法适合能重复利用所学动态做规划的场景，但稀疏数据的模型误差会传递；直接 Q 学习不需要建模，但稀疏转移和更新顺序会影响价值传播。此任务困难在于 B1 的双重语义和时间上限：进入 B1 或达到步数上限后的转移不再传播未来价值，但初始 B1 仍需允许决策。后续可探索函数逼近处理更大状态空间。', '', '课程资料：本地作业讲义及课程提供的 glucose_env.py；算法依据作业第 8、9 章。']
    lines += ['', '复现：将课程提供的 glucose_env.py 放在 assignment3 的上一级，在该目录执行 `python -m assignment3.main`；运行 `python sanity_check.py` 检查接口。实验会重生成本报告、简答和图表。', '', '消融结果反映这组数据下样本量对估计和策略的影响，但单次数据集不能衡量跨种子的波动。B4 的动作选择可以结合降糖效果和低血糖风险理解；具体选择还取决于经验估计的奖励和未来价值。']
    if supplemental:
        s, ma, qa = supplemental
        lines += ['', f'补充敏感性实验：另外用种子 2027 生成 2000 条数据，并让两条离线算法共用；{s} 的模型策略为 {ma}、Q 策略为 {qa}。这不是上述主实验的数据或评估结果，显示采样改变可能影响策略。']
    (OUT / 'report.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    if diff:
        answer = f'例如 {diff}：模型选择 {model.get_policy(diff)}，Q 选择 {q.get_policy(diff)}。该状态的访问数量及后续状态样本有限，模型估计误差可能改变规划结果。Q 的单次顺序更新和固定学习率导致价值传播方式不同。两种方法的估计误差与价值传播路径不同，也可能贡献差异。'
    elif supplemental:
        s, ma, qa = supplemental
        answer = f'主实验种子 2026 下两种策略在所有状态一致，因此没有不一致状态。补充实验使用种子 2027 的同一份 2000 条数据，{s} 上模型选择 {ma}、Q 选择 {qa}。采样变化会影响模型估计，Q 的单次顺序更新和固定学习率也改变价值传播。两种方法的估计误差与价值传播路径不同，也可能造成分歧。'
    else:
        answer = '本次 B2–B9 的策略没有不一致状态，无法从结果中举出符合题意的例子。有限采样下模型误差和 Q 的价值传播差异仍可能在其他种子产生分歧。B1 的初始状态决策可单独考察，但不应将其当作非终止状态对比。此结果不代表两种方法的价值估计相同。'
    analysis = '# 简答\n\n1. 稀疏访问对两条路线都有影响，不能无条件断言某一种总是更敏感。模型方法的低样本转移估计可能通过规划传播到其他状态，未访问组合还采用均匀先验。Q 学习则可能无法充分传播稀疏转移的价值，固定学习率还使估计受近期样本影响。具体敏感程度取决于覆盖、动态和更新次数。\n\n2. ' + answer + '\n'
    (OUT / 'analysis.md').write_text(analysis, encoding='utf-8')
    print('\n'.join(f'{k}: {v}' for k,v in metrics.items()))
    print('agreement', same, '/8; differing state', diff)

if __name__ == '__main__':
    main()
