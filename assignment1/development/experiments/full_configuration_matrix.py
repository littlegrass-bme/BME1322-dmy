from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))
import match_validation as mv

SCHEMA = 2


def resolved_profile(profile_name):
    ai = mv.make_ai(1, 5, 3, profile_name)
    names = (
        "use_tt", "use_threat_extension", "enable_progressive_neighborhood",
        "use_fast_move_features", "use_pn_shared_budget", "use_history_ordering",
        "use_pvs", "use_aspiration", "use_lmr", "use_tt_depth_replacement",
    )
    flags = {name: getattr(ai, name, None) for name in names}
    return {**mv.PROFILES[profile_name], "resolved_flags": flags}


PROFILES = {name: resolved_profile(name) for name in ("New", "Old")}


def configs(ns=None, ks=None):
    ns = list(range(5, 16) if ns is None else ns)
    ks = list(range(3, 16) if ks is None else ks)
    return [(n, k) for n in ns for k in ks if 3 <= k <= n]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def source_spec():
    paths = {
        "full_configuration_matrix.py": Path(__file__).resolve(),
        "gomoku_ai.py": ROOT / "gomoku_ai.py",
        "arena.py": ROOT / "arena.py",
        "random_ai.py": ROOT / "random_ai.py",
        "match_validation.py": Path(mv.__file__).resolve(),
    }
    return {"source_lf_sha256": {name: sha(path) for name, path in paths.items()}}


def git_state():
    try:
        commit = subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True, encoding="utf-8",
        ).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "-C", str(ROOT), "status", "--porcelain"],
            check=True, capture_output=True, text=True, encoding="utf-8",
        ).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        commit, dirty = None, None
    return commit, dirty


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        Path(temp_path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            os.unlink(temp_path)


def delta_color(delta):
    if delta is None:
        return "#d0d0d0"
    strength = min(abs(delta) / 0.5, 1.0)
    channel = round(255 - 100 * strength)
    return f"#{channel:02x}{channel:02x}ff" if delta > 0 else f"#ff{channel:02x}{channel:02x}"


def score_pair(wins, draws, losses):
    total = wins + draws + losses
    return (wins + 0.5 * draws) / total if total else None


def validate_checkpoint(data, expected):
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError("checkpoint schema mismatch")
    for key, value in expected.items():
        if data.get(key) != value:
            raise ValueError(f"checkpoint mismatch: {key}")
    games = data.get("games")
    if not isinstance(games, list) or len(games) % 2 or len(games) > 2 * expected["pairs"]:
        raise ValueError("invalid checkpoint games")
    if data.get("completed_pairs") != len(games) // 2:
        raise ValueError("checkpoint completed_pairs mismatch")
    return games


def summarize(n, k, pairs, limit, seed, games):
    wins = draws = losses = 0
    depth_total = depth_calls = nodes_total = new_calls = elapsed_total = 0
    max_times = []
    anomalies = {"timeouts": 0, "illegal": 0, "exceptions": 0}
    for game in games:
        if game["winner"] == 0:
            draws += 1
        elif (game["black_profile"] == "New" and game["winner"] == 1) or (
            game["white_profile"] == "New" and game["winner"] == 2
        ):
            wins += 1
        else:
            losses += 1
        reason = game["reason"]
        anomalies["timeouts"] += int("timeout" in reason)
        anomalies["illegal"] += int(reason.startswith("illegal"))
        anomalies["exceptions"] += int("exception" in reason)
        for color in ("black", "white"):
            if game[color + "_profile"] != "New":
                continue
            stats = game["stats_" + color]
            depth_total += sum(stats["depths"])
            depth_calls += len(stats["depths"])
            nodes_total += stats["nodes_total"]
            new_calls += stats["moves"]
            elapsed_total += stats["elapsed_total"]
            max_times.append(stats["max_elapsed"])
    total = len(games)
    rate = (wins + 0.5 * draws) / total if total else None
    return {
        "N": n, "K": k, "pairs": pairs, "games": total,
        "W": wins, "D": draws, "L": losses,
        "win_rate": wins / total if total else None,
        "score_rate": rate, "delta": rate - 0.5 if rate is not None else None,
        "mean_depth": depth_total / depth_calls if depth_calls else 0,
        "mean_nodes": nodes_total / new_calls if new_calls else 0,
        "mean_time": elapsed_total / new_calls if new_calls else 0,
        "max_time": max(max_times, default=0), "anomalies": anomalies,
        "mean_plies": sum(game["plies"] for game in games) / total if total else 0,
    }


def run_config(n, k, pairs, limit, seed, out, spec):
    checkpoint = Path(out) / f"n{n}_k{k}.json"
    expected = {
        "schema": SCHEMA, "N": n, "K": k, "pairs": pairs,
        "limit": limit, "seed": seed, "profiles": PROFILES,
        "source_lf_sha256": spec["source_lf_sha256"],
    }
    games = []
    if checkpoint.exists():
        games = validate_checkpoint(json.loads(checkpoint.read_text(encoding="utf-8")), expected)
    openings = mv.opening_set(n, pairs, seed)
    for pair_index in range(len(games) // 2, pairs):
        opening = openings[pair_index]
        for game_index, (black, white) in enumerate((("New", "Old"), ("Old", "New")), 1):
            game_seed = seed + pair_index * 1000 + game_index
            game = mv.play_game(n, k, limit, opening, black, white, game_seed)
            game.update(pair_index=pair_index, opening=opening)
            games.append(game)
        atomic_json(checkpoint, {**expected, "completed_pairs": pair_index + 1, "games": games})
    return summarize(n, k, pairs, limit, seed, games)


def render_matrix(rows, path, ns, ks, metric="score_rate"):
    try:
        import matplotlib.pyplot as plt
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Arial Unicode MS', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
    except ImportError:
        return False
    lookup = {(row["N"], row["K"]): row for row in rows}
    fig, ax = plt.subplots(figsize=(max(9.5, len(ns) * 0.85), max(7.0, len(ks) * 0.62)))
    ax.set_xlim(-0.5, len(ns) - 0.5)
    ax.set_ylim(len(ks) - 0.5, -0.5)
    ax.set_xticks(range(len(ns)), ns)
    ax.set_yticks(range(len(ks)), ks)
    ax.set_xlabel("棋盘尺寸 N", fontsize=10)
    ax.set_ylabel("获胜连珠数 K", fontsize=10)
    pairs = rows[0]["pairs"] if rows else 10
    games = rows[0]["games"] if rows else 20
    ax.set_title(
        f"新版 vs 旧版全配置对战矩阵：积分制评测 (胜-平-负)\n"
        f"每格 {games} 局 ({pairs} 对开局对称换先) | 单步思考时限：0.2s",
        fontsize=11, pad=12
    )
    for yi, k in enumerate(ks):
        for xi, n in enumerate(ns):
            row = lookup.get((n, k))
            if k > n:
                face, label = "#d0d0d0", "—"
            elif row is None or row.get("delta") is None:
                face, label = "#f1f1f1", "待测"
            else:
                face = delta_color(row["delta"])
                label = f"{row['W']}-{row['D']}-{row['L']}"
            ax.add_patch(plt.Rectangle((xi - 0.5, yi - 0.5), 1, 1, facecolor=face, edgecolor="white"))
            ax.text(xi, yi, label, ha="center", va="center", fontsize=8, color="#111111", fontweight="bold")
    fig.text(0.5, 0.015,
             "格子标注：胜-平-负  |  底色：蓝色（新版占优） 白色（持平） 红色（旧版占优） 灰色（无效配置）",
             ha="center", fontsize=8.5, color="#444444")
    fig.tight_layout(rect=[0, 0.04, 1, 1])
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return True


def export_docs(rows, destination, ns, ks):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["N", "K", "pairs", "games", "W", "D", "L", "score_rate", "delta"]
    with (destination / "full_matrix_summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(destination / "full_matrix_summary.json", rows)
    lookup = {(row["N"], row["K"]): row for row in rows}

    # matrix_wdl.md
    lines_wdl = ["| K \\ N | " + " | ".join(map(str, ns)) + " |", "|---|" + "|".join(["---:"] * len(ns)) + "|"]
    for k in ks:
        values = []
        for n in ns:
            row = lookup.get((n, k))
            if k > n:
                values.append("—")
            elif row is None:
                values.append("pending")
            else:
                values.append(f"{row['W']}-{row['D']}-{row['L']}")
        lines_wdl.append("| " + str(k) + " | " + " | ".join(values) + " |")
    (destination / "matrix_wdl.md").write_text("\n".join(lines_wdl) + "\n", encoding="utf-8")

    # matrix_score_rate.md
    lines_score = ["| K \\ N | " + " | ".join(map(str, ns)) + " |", "|---|" + "|".join(["---:"] * len(ns)) + "|"]
    for k in ks:
        values = []
        for n in ns:
            row = lookup.get((n, k))
            if k > n:
                values.append("—")
            elif row is None or row.get("score_rate") is None:
                values.append("pending")
            else:
                values.append(f"{row['score_rate'] * 100:.1f}% ({row['W']}-{row['D']}-{row['L']})")
        lines_score.append("| " + str(k) + " | " + " | ".join(values) + " |")
    (destination / "matrix_score_rate.md").write_text("\n".join(lines_score) + "\n", encoding="utf-8")

    # matrix_delta.md
    lines_delta = ["| K \\ N | " + " | ".join(map(str, ns)) + " |", "|---|" + "|".join(["---:"] * len(ns)) + "|"]
    for k in ks:
        values = []
        for n in ns:
            row = lookup.get((n, k))
            if k > n:
                values.append("—")
            elif row is None or row.get("delta") is None:
                values.append("pending")
            else:
                values.append(f"{row['delta'] * 100:+.1f}%")
        lines_delta.append("| " + str(k) + " | " + " | ".join(values) + " |")
    (destination / "matrix_delta.md").write_text("\n".join(lines_delta) + "\n", encoding="utf-8")

    render_matrix(rows, destination / "full_matrix_score_rate.png", ns, ks)
    render_matrix(rows, destination / "full_matrix_score_rate.svg", ns, ks)
    render_matrix(rows, destination / "full_matrix_delta.png", ns, ks, metric="delta")
    render_matrix(rows, destination / "full_matrix_delta.svg", ns, ks, metric="delta")
    # Also update assets/full_matrix.png and docs/full_matrix.png for direct report embedding
    render_matrix(rows, ROOT / "assets" / "full_matrix.png", ns, ks)
    render_matrix(rows, ROOT / "docs" / "full_matrix.png", ns, ks)
    render_matrix(rows, ROOT / "docs" / "full_matrix.svg", ns, ks)


def positive_finite(value):
    import math
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise argparse.ArgumentTypeError("must be finite and positive") from exc
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("must be finite and positive")
    return value


def unique_values(values, low, high, label, parser):
    if len(values) != len(set(values)) or any(value < low or value > high for value in values):
        parser.error(f"{label} values must be unique and between {low} and {high}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run the full New vs Old configuration matrix.")
    parser.add_argument("--pairs", type=int, default=10)
    parser.add_argument("--time-limit", type=positive_finite, default=0.2)
    parser.add_argument("--seed", type=int, default=20260929)
    parser.add_argument("--output", type=Path, default=Path(r"D:\大三上\人工智能\hw1\最终验证\full_matrix_20261007"))
    parser.add_argument("--n-values", type=int, nargs="+")
    parser.add_argument("--k-values", type=int, nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--render-only", action="store_true")
    parser.add_argument("--export-docs", type=Path)
    args = parser.parse_args(argv)
    ns = list(range(5, 16)) if args.n_values is None else args.n_values
    ks = list(range(3, 16)) if args.k_values is None else args.k_values
    unique_values(ns, 5, 15, "N", parser)
    unique_values(ks, 3, 15, "K", parser)
    if args.pairs < 1 or args.workers < 1:
        parser.error("pairs and workers must be positive")
    config_list = configs(ns, ks)
    spec = source_spec()
    commit, dirty = git_state()
    manifest = {
        "schema": SCHEMA, "N_values": ns, "K_values": ks,
        "configs": [list(config) for config in config_list], "pairs": args.pairs,
        "limit": args.time_limit, "seed": args.seed, "profiles": PROFILES,
        "source_lf_sha256": spec["source_lf_sha256"], "workers": args.workers,
        "git_commit": commit, "git_dirty": dirty, "cpu": platform.processor(),
        "python": sys.version, "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "results": [],
    }
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(old, dict) or old.get("schema") != SCHEMA:
            raise ValueError("manifest schema mismatch")
        keys_to_check = ("N_values", "K_values", "configs", "pairs", "limit", "seed", "profiles")
        if not args.render_only:
            keys_to_check += ("source_lf_sha256",)
        for key in keys_to_check:
            if old.get(key) != manifest[key]:
                raise ValueError(f"manifest mismatch: {key}")
        if args.render_only:
            for key in ("workers", "git_commit", "git_dirty", "cpu", "python", "timestamp_utc"):
                if key in old:
                    manifest[key] = old[key]
        manifest["results"] = old.get("results", [])
    done = {(row["N"], row["K"]): row for row in manifest["results"]}
    if not args.render_only:
        todo = [config for config in config_list if config not in done]
        started = time.monotonic()
        if args.workers == 1:
            for index, (n, k) in enumerate(todo, 1):
                done[(n, k)] = run_config(n, k, args.pairs, args.time_limit, args.seed, args.output, spec)
                manifest["results"] = [done[config] for config in config_list if config in done]
                atomic_json(manifest_path, manifest)
                print(f"({n}, {k}) done; {len(done)}/{len(config_list)} configs; {time.monotonic() - started:.1f}s elapsed", flush=True)
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                futures = {executor.submit(run_config, n, k, args.pairs, args.time_limit, args.seed, args.output, spec): (n, k)
                           for n, k in todo}
                for future in as_completed(futures):
                    n, k = futures[future]
                    done[(n, k)] = future.result()
                    manifest["results"] = [done[config] for config in config_list if config in done]
                    atomic_json(manifest_path, manifest)
                    print(f"({n}, {k}) done; {len(done)}/{len(config_list)} configs; {time.monotonic() - started:.1f}s elapsed", flush=True)
    rows = [done[config] for config in config_list if config in done]
    manifest["results"] = rows
    atomic_json(manifest_path, manifest)
    render_matrix(rows, args.output / "full_matrix.png", ns, ks)
    render_matrix(rows, args.output / "full_matrix.svg", ns, ks)
    if args.export_docs:
        export_docs(rows, args.export_docs, ns, ks)


if __name__ == "__main__":
    main()
