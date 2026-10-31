"""复现作业实验并生成四张中文图；不写入或覆盖 Markdown。"""
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from glucose_env import GlucoseEnv, collect_random_episodes
from assignment3.model_based import ModelBasedAgent
from assignment3.q_learning import QLearningAgent

STATES = [f"B{i}" for i in range(1, 10)]
ACTIONS = ["w", "g", "i1", "i2"]
OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"
ACTIONS_CN = {"w": "观察", "g": "补糖", "i1": "小剂量胰岛素", "i2": "大剂量胰岛素"}
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def evaluate(agent):
    returns, steps, target_steps, failures = [], 0, 0, 0
    for i in range(500):
        env = GlucoseEnv(seed=100000 + i)
        state = env.reset()
        total = 0.0
        while True:
            state, reward, done, _ = env.step(agent.get_policy(state))
            total += reward
            steps += 1
            target_steps += state == "B3"
            if done:
                failures += state == "B1"
                break
        returns.append(total)
    return {"回报均值": float(np.mean(returns)), "回报标准差": float(np.std(returns)),
            "B3步数比例": target_steps / steps, "B1终止率": failures / 500,
            "评估步数": steps}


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
                next_state, reward, done, _ = env.step(action)
                agent.update(state, action, reward, next_state, done)
                total += reward
                state = next_state
                if done:
                    break
            rewards.append(total)
            if decay:
                agent.decay_epsilon()
        curves.append(np.convolve(rewards, np.ones(50) / 50, mode="valid"))
    return np.asarray(curves)


def main():
    FIG.mkdir(exist_ok=True)
    episodes = collect_random_episodes(n_episodes=2000, seed=2026)
    counts, models, metrics = {}, {}, {}
    for n in (500, 1000, 2000):
        counts[n] = Counter((s, a) for ep in episodes[:n] for s, a, _, _, _ in ep)
        model = ModelBasedAgent(STATES, ACTIONS)
        model.learn_model(episodes[:n])
        model.run_value_iteration()
        models[n] = model
        metrics[f"模型 {n} 回合"] = evaluate(model)
    q = QLearningAgent(STATES, ACTIONS)
    q.learn(episodes)
    metrics["Q学习 2000 回合"] = evaluate(q)

    pairs = [(s, a) for s in STATES for a in ACTIONS]
    ordered = sorted(pairs, key=lambda pair: counts[2000][pair])
    fig, ax = plt.subplots(figsize=(11, 10))
    y = np.arange(len(ordered))
    for offset, n in zip((-.24, 0, .24), (500, 1000, 2000)):
        ax.barh(y + offset, [counts[n][p] for p in ordered], height=.23, label=f"{n}回合")
    ax.set_yticks(y, [f"{s}/{ACTIONS_CN[a]}" for s, a in ordered])
    ax.invert_yaxis()
    ax.set(title="随机数据中各状态—动作访问次数", xlabel="转移条数", ylabel="状态 / 动作")
    ax.legend(title="数据前缀")
    fig.tight_layout(); fig.savefig(FIG / "visits.png", dpi=180); plt.close(fig)

    base = models[2000]
    q_values = np.array([[q.get_q_value(s, a) for a in ACTIONS] for s in STATES])
    vmax = np.max(np.abs(q_values))
    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(q_values, cmap="coolwarm", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set(title="Q 学习动作价值（2000回合）", xlabel="动作", ylabel="状态",
           xticks=np.arange(4), xticklabels=[ACTIONS_CN[a] for a in ACTIONS],
           yticks=np.arange(9), yticklabels=STATES)
    for i in range(9):
        best_j = int(np.argmax(q_values[i]))
        for j in range(4):
            ax.text(j, i, f"{q_values[i,j]:.2f}", ha="center", va="center",
                    fontsize=9, fontweight="bold" if j == best_j else "normal",
                    color="black" if j == best_j else "#333333")
        ax.add_patch(plt.Rectangle((best_j - .48, i - .48), .96, .96,
                                   fill=False, edgecolor="black", linewidth=2.0))
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor="none", edgecolor="black", linewidth=2,
                             label="该状态最大 Q 值")], loc="upper left", bbox_to_anchor=(1.18, 1))
    fig.colorbar(im, ax=ax, label="Q 值", shrink=.82)
    fig.tight_layout()
    fig.savefig(FIG / "q_values.png", dpi=180); plt.close(fig)

    tv, r_mae = {}, {}
    for n in (500, 1000, 2000):
        p_dist = []
        rewards_abs = []
        for s, a in pairs:
            p_n = models[n].get_transition(s, a)
            p_ref = base.get_transition(s, a)
            p_dist.append(.5 * sum(abs(p_n.get(ns, 0.0) - p_ref.get(ns, 0.0)) for ns in STATES))
            rewards_abs.append(abs(models[n].get_reward(s, a) - base.get_reward(s, a)))
        tv[n] = p_dist
        r_mae[n] = float(np.mean(rewards_abs))
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    means = [np.mean(tv[n]) for n in (500, 1000, 2000)]
    axes[0].plot([500, 1000, 2000], means, marker="o")
    for n, value in zip((500, 1000, 2000), means):
        axes[0].annotate(f"{value:.4f}", (n, value), xytext=(0, 7), textcoords="offset points", ha="center")
    axes[0].set(title="36项平均转移总变差距离", xlabel="数据前缀回合数",
                ylabel="平均 TV（对比2000回合）", xticks=[500, 1000, 2000])
    axes[0].margins(y=0.18)
    axes[1].plot([500, 1000, 2000], [r_mae[n] for n in (500, 1000, 2000)],
                 marker="o", color="tab:orange")
    for n in (500, 1000, 2000):
        axes[1].annotate(f"{r_mae[n]:.4f}", (n, r_mae[n]), xytext=(0, 7), textcoords="offset points", ha="center")
    axes[1].set(title="36项平均奖励绝对差", xlabel="数据前缀回合数",
                ylabel="平均绝对差（对比2000回合）", xticks=[500, 1000, 2000])
    axes[1].margins(y=0.18)
    fig.suptitle("数据量消融：2000回合经验模型为参照（非真实环境模型）")
    fig.tight_layout(); fig.savefig(FIG / "ablation.png", dpi=180); plt.close(fig)

    curves = {"固定 ε=0.3": online(False), "衰减 ε: 0.3×0.995，最低0.05": online(True)}
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(50, 1001)
    for label, arr in curves.items():
        mean, std = arr.mean(axis=0), arr.std(axis=0)
        ax.plot(x, mean, label=label)
        ax.fill_between(x, mean - std, mean + std, alpha=.18)
    ax.set(title="在线 Q 学习：五个随机种子", xlabel="回合数",
           ylabel="50回合滑动平均无折扣回报")
    ax.legend(title="探索率设置；阴影为±1标准差")
    fig.tight_layout(); fig.savefig(FIG / "online.png", dpi=180); plt.close(fig)

    extra_data = collect_random_episodes(n_episodes=2000, seed=2027)
    extra_model = ModelBasedAgent(STATES, ACTIONS)
    extra_model.learn_model(extra_data)
    extra_model.run_value_iteration()
    extra_q = QLearningAgent(STATES, ACTIONS)
    extra_q.learn(extra_data)
    same = sum(models[2000].get_policy(s) == q.get_policy(s) for s in STATES[1:])
    result = {"数据种子": 2026, "训练回合数": 2000, "评估回合数": 500,
              "评估指标": metrics,
              "2000回合模型策略": {s: base.get_policy(s) for s in STATES},
              "模型策略_按数据量": {str(n): {s: models[n].get_policy(s) for s in STATES}
                                for n in (500, 1000, 2000)},
              "2000回合模型价值": {s: base.get_value(s) for s in STATES},
              "Q策略": {s: q.get_policy(s) for s in STATES},
              "Q表": {s: {a: q.get_q_value(s, a) for a in ACTIONS} for s in STATES},
              "各状态动作访问数": {str(n): {f"{s}/{a}": counts[n][s, a] for s, a in pairs}
                                  for n in (500, 1000, 2000)},
              "36项转移TV_相对2000经验模型": {str(n): dict(zip([f"{s}/{a}" for s, a in pairs], tv[n]))
                                                for n in tv},
              "36项奖励绝对误差": {str(n): {f"{s}/{a}": abs(models[n].get_reward(s,a)-base.get_reward(s,a))
                                              for s,a in pairs} for n in (500,1000)},
              "奖励MAE_相对2000经验模型": {str(n): r_mae[n] for n in r_mae},
              "策略一致率_B2至B9": f"{same}/8",
              "补充实验_种子2027_策略": {"模型": {s: extra_model.get_policy(s) for s in STATES},
                                      "Q学习": {s: extra_q.get_policy(s) for s in STATES}},
              "在线末窗回报_五种子": {k: {"各种子": v[:, -1].tolist(), "均值": float(v[:, -1].mean()),
                                          "标准差": float(v[:, -1].std())} for k, v in curves.items()}}
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
