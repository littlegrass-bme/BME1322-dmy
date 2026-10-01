"""Reproducible Fast Move Feature OFF/ON equivalence and timing validation."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve()
ASSIGNMENT = HERE.parents[1]
sys.path.insert(0, str(ASSIGNMENT))
from gomoku_ai import MATE, GomokuAI, _Position  # noqa: E402
from experiments import search_optimization_ablation as soa  # noqa: E402

PROFILE_SETTINGS = {
    "B0": {"base": "B0", "fast_move_features": False, "pn_shared_budget": False},
    "B1": {"base": "B1", "fast_move_features": False, "pn_shared_budget": False},
    "B2": {"base": "B2", "fast_move_features": False, "pn_shared_budget": False},
    "B3": {"base": "B3", "fast_move_features": False, "pn_shared_budget": False},
    "Final candidate": {"base": "B3", "fast_move_features": True, "pn_shared_budget": True},
    "submitted_default": {"base": None, "fast_move_features": True, "pn_shared_budget": False},
}


def profile_flags(profile):
    if profile not in PROFILE_SETTINGS:
        raise ValueError(f"unknown profile: {profile}")
    base = PROFILE_SETTINGS[profile]["base"]
    base_flags = (soa.CONFIG_FLAGS[base] if base is not None else
                  {"tt": True, "threat_extension": True, "progressive_neighborhood": False})
    return {
        **base_flags,
        "fast_move_features": PROFILE_SETTINGS[profile]["fast_move_features"],
        "pn_shared_budget": PROFILE_SETTINGS[profile]["pn_shared_budget"],
        "history_ordering": False, "tt_depth_replacement": False,
        "pvs": False, "aspiration": False, "lmr": False,
    }


def make_ai_profile(player, n, k, profile):
    """Pure experimental factory; leaves public constructor/configure semantics intact."""
    flags = profile_flags(profile)
    if profile == "submitted_default":
        # Deliberately use the formal constructor, not a historical configure preset.
        ai = GomokuAI(player, n, k)
        actual = (ai.use_tt, ai.use_threat_extension, ai.enable_progressive_neighborhood,
                  ai.use_fast_move_features, ai.use_pn_shared_budget)
        expected = (True, True, False, True, False)
        if actual != expected:
            raise RuntimeError(f"submitted constructor defaults differ: {actual} != {expected}")
    else:
        ai = GomokuAI(player, n, k).configure(PROFILE_SETTINGS[profile]["base"])
        ai.use_fast_move_features = flags["fast_move_features"]
        ai.use_pn_shared_budget = flags["pn_shared_budget"]
    # Freeze every non-profile experiment switch to OFF.
    ai.use_history_ordering = False
    ai.use_tt_depth_replacement = False
    ai.use_pvs = False
    ai.use_aspiration = False
    ai.use_lmr = False
    ai.use_fast_move_features = flags["fast_move_features"]
    ai.use_pn_shared_budget = flags["pn_shared_budget"]
    return ai


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def build_manifest(args):
    repo = ASSIGNMENT.parent
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo,
                                check=True, capture_output=True, text=True).stdout.strip()
    except Exception:
        commit = None
    try:
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=repo,
                                    check=True, capture_output=True, text=True).stdout.strip())
    except Exception:
        dirty = None
    if getattr(args, "command", "fast") == "fixed":
        parameters = {
            "command": "fixed",
            "fixture_ids": args.fixture_ids,
            "profiles": args.profiles,
            "depths": args.depths,
            "time_cap": args.time_cap,
            "output_root": args.output_root,
        }
    else:
        parameters = {
            "command": "fast",
            "fixture_ids": args.fixture_ids,
            "rounds": args.rounds,
            "fixed_depth": args.fixed_depth,
            "fixed_time": args.fixed_time,
            "depth_budget": args.depth_budget,
            "config": "B3",
            "feature_modes": [False, True],
            "search_features": {"history_ordering": False, "tt_depth_replacement": False,
                                "pvs": False, "aspiration": False,
                                "pn_shared_budget": False, "lmr": False},
        }
    return {
        "git_commit": commit,
        "git_dirty": dirty,
        "sha256": {
            "gomoku_ai.py": _sha256(ASSIGNMENT / "gomoku_ai.py"),
            "final_validation.py": _sha256(HERE),
            "search_optimization_ablation.py": _sha256(HERE.parent / "search_optimization_ablation.py"),
        },
        "python_version": sys.version,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "parameters": parameters,
    }


def _position_fingerprint(position):
    return (
        tuple(position.cells), tuple(tuple(row) for row in position.counts),
        tuple(None if table is None else tuple(sorted(table.items())) for table in position.wins),
        tuple(position.bits), tuple(position.neighbors),
        None if position.neighbors_r1 is None else tuple(position.neighbors_r1),
        position.empty_count, position.window_score,
    )


def compare_feature_equivalence(fixtures):
    """Compare reference/projected features and complete candidate orders."""
    comparisons = 0
    max_error = 0.0
    order_comparisons = 0
    failures = []
    for fixture in fixtures:
        snapshot_board = [row[:] for row in fixture["board"]]
        ai = GomokuAI(fixture["player"], fixture["N"], fixture["K"]).configure("B3")
        ai._deadline = float("inf")
        ai.stats = {}
        position = _Position(ai, fixture["board"])
        original = _position_fingerprint(position)
        moves = [i for i, value in enumerate(position.cells) if value == 0]
        for player in (1, 2):
            for cell in moves:
                before = _position_fingerprint(position)
                old = ai._move_features_simulated(position, cell, player)
                if _position_fingerprint(position) != before:
                    failures.append({"fixture_id": fixture["id"], "kind": "simulated_position_mutation",
                                     "cell": cell, "player": player})
                new = ai._move_features_projected(position, cell, player)
                comparisons += 1
                if old[:2] != new[:2]:
                    failures.append({"fixture_id": fixture["id"], "cell": cell,
                                     "player": player, "kind": "features", "old": old, "new": new})
                error = abs(old[2] - new[2])
                max_error = max(max_error, error)
                if error > 1e-9:
                    failures.append({"fixture_id": fixture["id"], "cell": cell,
                                     "player": player, "kind": "score", "error": error})
                if _position_fingerprint(position) != before:
                    failures.append({"fixture_id": fixture["id"], "kind": "position_mutation",
                                     "cell": cell, "player": player})
            ai.use_fast_move_features = False
            old_order = ai.order_moves(position, moves, player)
            ai.use_fast_move_features = True
            new_order = ai.order_moves(position, moves, player)
            order_comparisons += 1
            if old_order != new_order:
                failures.append({"fixture_id": fixture["id"], "player": player,
                                 "kind": "order", "old": old_order, "new": new_order})
            if _position_fingerprint(position) != original:
                failures.append({"fixture_id": fixture["id"], "player": player,
                                 "kind": "order_position_mutation"})
        if fixture["board"] != snapshot_board:
            failures.append({"fixture_id": fixture["id"], "kind": "input_mutation"})
    return {"comparisons": comparisons, "order_comparisons": order_comparisons,
            "max_error": max_error, "failures": failures,
            "equivalence_pass": not failures}


def _run_paired(fixture, mode, args, round_index):
    # Alternate which path runs first to reduce systematic order bias.
    feature_order = [False, True] if (round_index + (mode == "fixed_time")) % 2 == 0 else [True, False]
    rows = {}
    for enabled in feature_order:
        row = soa.run_case(
            fixture, "B3", mode,
            fixed_depth=args.fixed_depth,
            fixed_time=args.fixed_time,
            depth_time_limit=args.depth_budget,
            fast_features=enabled,
        )
        if mode == "fixed_depth":
            empty_count = sum(value == 0 for board_row in fixture["board"] for value in board_row)
            row["requested_depth"] = args.fixed_depth
            row["effective_depth_target"] = min(args.fixed_depth, empty_count)
            if row.get("tactical_correct") is True and fixture["strategy"] == "immediate_win":
                row["early_exit"] = "proven_immediate_win"
            elif row.get("tactical_correct") is True and fixture["strategy"] == "forced_block":
                row["early_exit"] = "proven_immediate_block"
            elif row.get("tactical_correct") is True and fixture["strategy"] == "only_empty_cell":
                row["early_exit"] = "proven_only_empty_cell"
            elif row.get("depth", 0) >= row["effective_depth_target"]:
                row["early_exit"] = None
            elif (isinstance(row.get("score"), (int, float))
                  and row["score"] > MATE / 2):
                proof = prove_search_early_win(fixture, row)
                if proof is not None:
                    row["early_exit"] = "proven_search_win"
                    row["early_exit_proof"] = proof
                else:
                    row["early_exit"] = "incomplete"
            elif row.get("depth", 0) < row["effective_depth_target"]:
                row["early_exit"] = "incomplete"
        rows[enabled] = row
    return rows


def prove_search_early_win(fixture, row):
    """Rule-check a mate-scored move without consulting the search oracle label."""
    move = row.get("move")
    if (not isinstance(move, (tuple, list)) or len(move) != 2
            or any(not isinstance(v, int) or isinstance(v, bool) for v in move)):
        return None
    r, c = move
    board = [line[:] for line in fixture["board"]]
    n, k, player = fixture["N"], fixture["K"], fixture["player"]
    if not (0 <= r < n and 0 <= c < n) or board[r][c] != 0:
        return None
    board[r][c] = player
    own_win_now = soa.has_win(board, player, k)
    # Once the move itself wins, post-game winning-cell enumeration is not
    # meaningful; winning_cells intentionally preserves legacy behavior there.
    own_points = [] if own_win_now else soa.winning_cells(board, player, k)
    opponent_points = [] if own_win_now else soa.winning_cells(board, 3 - player, k)
    fork = len(own_points) >= 2 and not opponent_points
    forced = own_win_now or fork
    if not forced:
        return None
    return {
        "move": [r, c],
        "own_immediate_winning_cells_after_move": own_points,
        "opponent_immediate_winning_cells_after_move": opponent_points,
        "forced_win_boolean": True,
        "own_win_now": own_win_now,
    }


def _has_valid_early_exit_proof(row):
    proof = row.get("early_exit_proof")
    if not isinstance(proof, dict) or proof.get("forced_win_boolean") is not True:
        return False
    own_points = proof.get("own_immediate_winning_cells_after_move")
    opponent_points = proof.get("opponent_immediate_winning_cells_after_move")
    return (proof.get("own_win_now") is True
            or (isinstance(own_points, list) and len(own_points) >= 2
                and opponent_points == []))


def _median(values):
    return statistics.median(values) if values else None


def summarize(records, fixtures, args, equivalence):
    paired = defaultdict(dict)
    anomalies = []
    for row in records:
        key = (row["fixture_id"], row["round"], row["mode"])
        paired[key][row["fast_features"]] = row
        if row.get("error") or not row.get("stable"):
            anomalies.append({"fixture_id": row["fixture_id"], "round": row["round"],
                              "mode": row["mode"], "fast_features": row["fast_features"],
                              "error": row.get("error"), "stable": row.get("stable")})
    eligible_reductions = []
    score_failures = []
    stable_failures = []
    incomplete = []
    depth_regression = []
    fixed_time_depths = defaultdict(lambda: {False: [], True: []})
    per_fixture = {}
    for key, rows in paired.items():
        if False not in rows or True not in rows:
            anomalies.append({"pair": list(key), "error": "missing OFF/ON result"})
            continue
        off, on = rows[False], rows[True]
        if off.get("stable") is not True or on.get("stable") is not True:
            stable_failures.append(list(key))
        if key[2] == "fixed_depth":
            if (off.get("score") is not None and on.get("score") is not None
                    and abs(off["score"] - on["score"]) > 1e-9):
                score_failures.append({"pair": list(key), "off_score": off["score"],
                                       "on_score": on["score"],
                                       "difference": abs(off["score"] - on["score"])})
            for name, row in (("OFF", off), ("ON", on)):
                effective_target = row.get("effective_depth_target", args.fixed_depth)
                if (row.get("feature_calls", 0) > 0 and row.get("depth", 0) < effective_target
                        and not (row.get("early_exit") == "proven_search_win"
                                 and _has_valid_early_exit_proof(row))):
                    incomplete.append({"pair": list(key), "mode": name,
                                       "depth": row.get("depth", 0),
                                       "requested_target": row.get("requested_depth", args.fixed_depth),
                                       "effective_target": effective_target,
                                       "reason": row.get("early_exit") or "incomplete"})
            fixture_key = key[0]
            per_fixture.setdefault(fixture_key, {False: [], True: []})
        else:
            fixed_time_depths[key[0]][False].append(off.get("depth", 0))
            fixed_time_depths[key[0]][True].append(on.get("depth", 0))
        if (key[2] == "fixed_depth" and off.get("feature_calls", 0) > 0
                and on.get("feature_calls", 0) > 0):
            per_fixture[key[0]][False].append(off.get("elapsed", 0.0))
            per_fixture[key[0]][True].append(on.get("elapsed", 0.0))

    for fixture_id, modes in fixed_time_depths.items():
        off_median = _median(modes[False])
        on_median = _median(modes[True])
        if off_median is not None and on_median is not None and on_median < off_median:
            depth_regression.append({"fixture_id": fixture_id, "off_median_depth": off_median,
                                     "on_median_depth": on_median})
    for fixture_id, values in per_fixture.items():
        off_median = _median(values[False])
        on_median = _median(values[True])
        if off_median is not None and on_median is not None and off_median > 0:
            eligible_reductions.append((off_median - on_median) / off_median)
    fixture_medians = {
        fixture_id: {"fixed_depth_elapsed_off_median": _median(values[False]),
                     "fixed_depth_elapsed_on_median": _median(values[True]),
                     "fixed_time_depth_off_median": _median(fixed_time_depths[fixture_id][False]),
                     "fixed_time_depth_on_median": _median(fixed_time_depths[fixture_id][True])}
        for fixture_id, values in per_fixture.items()
    }
    median_reduction = _median(eligible_reductions)
    hash_integrity = equivalence.get("runner_hash_integrity", True)
    missing_pairs = [item for item in anomalies if item.get("error") == "missing OFF/ON result"]
    gate_pass = (equivalence["equivalence_pass"] and hash_integrity
                 and not stable_failures and not score_failures
                 and not incomplete and not depth_regression and not missing_pairs
                 and median_reduction is not None
                 and median_reduction >= 0.10)
    return {
        "equivalence_pass": equivalence["equivalence_pass"],
        "runner_hash_integrity": hash_integrity,
        "feature_comparisons": equivalence["comparisons"],
        "order_comparisons": equivalence["order_comparisons"],
        "feature_max_error": equivalence["max_error"],
        "feature_failures": equivalence["failures"],
        "median_elapsed_reduction": median_reduction,
        "timing_pairs_with_feature_calls": len(eligible_reductions),
        "depth_regression_fixture_ids": depth_regression,
        "fixed_depth_incomplete_records": incomplete,
        "score_failures": score_failures,
        "stable_failures": stable_failures,
        "anomalies": anomalies,
        "missing_pairs": missing_pairs,
        "fixture_medians": fixture_medians,
        "gate_pass": gate_pass,
        "gate_thresholds": {"score_tolerance": 1e-9, "median_elapsed_reduction_min": 0.10,
                            "fixed_depth": args.fixed_depth,
                            "fixed_time_depth_must_not_regress_per_fixture": True},
    }


def run_fast(args):
    manifest = build_manifest(args)
    all_fixtures = soa.build_fixtures()
    if args.fixture_ids:
        wanted = set(args.fixture_ids)
        fixtures = [f for f in all_fixtures if f["id"] in wanted]
        missing = wanted - {f["id"] for f in fixtures}
        if missing:
            raise ValueError("unknown fixture id(s): " + ", ".join(sorted(missing)))
    else:
        fixtures = all_fixtures
    if not fixtures:
        raise ValueError("at least one fixture is required")
    equivalence = compare_feature_equivalence(fixtures)
    records = []
    for fixture_index, fixture in enumerate(fixtures, 1):
        for round_index in range(args.rounds):
            for mode in ("fixed_depth", "fixed_time"):
                results = _run_paired(fixture, mode, args, round_index + fixture_index)
                for enabled in (False, True):
                    row = dict(results[enabled])
                    row["round"] = round_index + 1
                    row["fast_features"] = enabled
                    records.append(row)
        print(f"[{fixture_index}/{len(fixtures)}] {fixture['id']} complete", flush=True)
    final_hashes = {
        "gomoku_ai.py": _sha256(ASSIGNMENT / "gomoku_ai.py"),
        "final_validation.py": _sha256(HERE),
        "search_optimization_ablation.py": _sha256(HERE.parent / "search_optimization_ablation.py"),
    }
    hash_integrity = final_hashes == manifest["sha256"]
    equivalence["runner_hash_integrity"] = hash_integrity
    equivalence["final_sha256"] = final_hashes
    summary = summarize(records, fixtures, args, equivalence)
    out_root = Path(args.output_root)
    out_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_dir = out_root / f"fast_{stamp}"
    suffix = 1
    while result_dir.exists():
        result_dir = out_root / f"fast_{stamp}_{suffix}"
        suffix += 1
    result_dir.mkdir()
    payload = {"manifest": manifest, "fixture_count": len(fixtures),
               "round_count": args.rounds, "equivalence": equivalence,
               "summary": summary, "records": records}
    json_path = result_dir / "fast_validation.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_path = result_dir / "fast_validation.csv"
    columns = sorted({key for row in records for key in row} | {"round", "fast_features"})
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in records:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list))
                             else value for key, value in row.items()})
    summary_path = result_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Result directory: {result_dir}")
    print(f"Gate pass: {summary['gate_pass']}; median elapsed reduction: {summary['median_elapsed_reduction']}")
    return payload


def run_fixed_case(fixture, profile, depth, time_cap):
    flags = profile_flags(profile)
    config = PROFILE_SETTINGS[profile]["base"] or "submitted_default"

    def factory(player, n, k):
        measured = soa.InstrumentedGomokuAI(player, n, k)
        configured = make_ai_profile(player, n, k, profile)
        # Keep measurement-only counters while adopting the exact pure-profile
        # instance state; submitted_default still comes straight from __init__.
        measured.__dict__.update(configured.__dict__)
        return measured

    row = soa.run_case(
        fixture, config, "fixed_depth", fixed_depth=depth,
        depth_time_limit=time_cap,
        fast_features=flags["fast_move_features"],
        pn_shared_budget=flags["pn_shared_budget"],
        ai_factory=factory,
    )
    requested = depth
    actual = row.get("depth", 0)
    row.update({
        "profile": profile,
        "profile_flags": flags,
        "requested_depth": requested,
        "actual_depth": actual,
        "target_completed": actual >= requested,
        "time_cap": time_cap,
        "extensions": row.get("extensions", 0),
        "stable_failure": not bool(row.get("stable")),
        "internal_budget_exhaustion": bool(row.get("timed_out")),
        "early_solved": False,
        "early_tactical_return": False,
    })
    proof = None
    if (actual < requested and isinstance(row.get("score"), (int, float))
            and row["score"] > MATE / 2):
        proof = prove_search_early_win(fixture, row)
    if actual >= requested:
        reason = "target_completed"
    elif row.get("tactical_correct") is True and fixture["strategy"] == "immediate_win":
        reason = "immediate_win_return"
        row["early_tactical_return"] = True
    elif row.get("tactical_correct") is True and fixture["strategy"] == "forced_block":
        reason = "immediate_block_return"
        row["early_tactical_return"] = True
    elif proof is not None:
        reason = "MATE_proven"
        row["early_solved"] = True
        row["early_exit_proof"] = proof
    else:
        empty_count = sum(value == 0 for line in fixture["board"] for value in line)
        if empty_count < requested and actual >= empty_count:
            reason = "empty_count_upper_bound"
        elif row.get("timed_out"):
            reason = "internal_budget_exhaustion"
        elif actual >= 64:
            reason = "maxdepth_limit"
        elif row.get("tactical_correct") is True and fixture["strategy"] == "only_empty_cell":
            reason = "only_empty_cell_return"
            row["early_tactical_return"] = True
        else:
            reason = "incomplete"
    row["reason"] = reason
    row["early_exit_proof"] = proof
    row["legal_nonmutation"] = bool(row.get("legal") and row.get("board_unchanged"))
    return row


def _metric_row(rows, keys):
    samples = list(rows)
    completed = [row for row in samples if row["target_completed"]]
    proven = [row for row in samples if row.get("oracle_status") == "proven"]
    proven_completed = [row for row in proven if row["target_completed"]]
    correct_all = [row for row in proven if row.get("tactical_correct") is True]
    correct_completed = [row for row in proven_completed if row.get("tactical_correct") is True]
    n_proven = len(proven)
    n_proven_completed = len(proven_completed)
    mean = lambda field: (statistics.mean([row.get(field, 0) or 0 for row in samples])
                          if samples else None)
    return {
        **keys,
        "samples_all": len(samples),
        "target_completed_count": len(completed),
        "completion_rate": len(completed) / len(samples) if samples else None,
        "proven_tactical_total": n_proven,
        "proven_tactical_correct_total": len(correct_all),
        "proven_tactical_completed": n_proven_completed,
        "proven_tactical_completed_correct": len(correct_completed),
        "accuracy_among_completed": (len(correct_completed) / n_proven_completed
                                      if n_proven_completed else None),
        "time_capped_overall_accuracy": (len(correct_all) / n_proven if n_proven else None),
        "unknown_count": sum(row.get("oracle_status") == "unknown" for row in samples),
        "not_applicable_count": sum(row.get("oracle_status") == "not_applicable" for row in samples),
        "early_solved_count": sum(bool(row.get("early_solved")) for row in samples),
        "early_tactical_return_count": sum(bool(row.get("early_tactical_return")) for row in samples),
        "mean_actual_depth": mean("actual_depth"),
        "mean_nodes": mean("nodes"),
        "mean_time": mean("elapsed"),
        "max_time": max((row.get("elapsed", 0) or 0 for row in samples), default=None),
        "stable_failures": sum(bool(row.get("stable_failure")) for row in samples),
        "internal_budget_exhaustions": sum(bool(row.get("internal_budget_exhaustion")) for row in samples),
    }


def summarize_fixed(records):
    by_profile_depth = defaultdict(list)
    by_profile_nk_depth = defaultdict(list)
    by_profile_strategy_depth = defaultdict(list)
    for row in records:
        by_profile_depth[(row["profile"], row["requested_depth"])].append(row)
        by_profile_nk_depth[(row["profile"], row["N"], row["K"], row["requested_depth"])].append(row)
        by_profile_strategy_depth[(row["profile"], row["expected_strategy"], row["requested_depth"])].append(row)
    return {
        "by_profile_depth": [_metric_row(rows, {"profile": key[0], "requested_depth": key[1]})
                             for key, rows in sorted(by_profile_depth.items())],
        "by_profile_nk_depth": [_metric_row(rows, {"profile": key[0], "N": key[1], "K": key[2],
                                                   "requested_depth": key[3]})
                                for key, rows in sorted(by_profile_nk_depth.items())],
        "by_profile_strategy_depth": [_metric_row(rows, {"profile": key[0], "strategy": key[1],
                                                         "requested_depth": key[2]})
                                      for key, rows in sorted(by_profile_strategy_depth.items())],
        "stable_failure_records": [row for row in records if row.get("stable_failure")],
        "internal_budget_exhaustion_records": [row for row in records
                                               if row.get("internal_budget_exhaustion")],
    }


def run_fixed(args):
    manifest = build_manifest(args)
    fixtures = soa.build_fixtures()
    if args.fixture_ids:
        wanted = set(args.fixture_ids)
        fixtures = [fixture for fixture in fixtures if fixture["id"] in wanted]
        missing = wanted - {fixture["id"] for fixture in fixtures}
        if missing:
            raise ValueError("unknown fixture id(s): " + ", ".join(sorted(missing)))
    if not fixtures:
        raise ValueError("at least one fixture is required")
    unknown_profiles = set(args.profiles) - set(PROFILE_SETTINGS)
    if unknown_profiles:
        raise ValueError("unknown profile(s): " + ", ".join(sorted(unknown_profiles)))
    records = []
    total = len(fixtures) * len(args.profiles) * len(args.depths)
    completed = 0
    for fixture in fixtures:
        for profile in args.profiles:
            for depth in args.depths:
                record = run_fixed_case(fixture, profile, depth, args.time_cap)
                records.append(record)
                completed += 1
        print(f"[{completed}/{total}] {fixture['id']} all profiles complete", flush=True)
    final_hashes = {
        "gomoku_ai.py": _sha256(ASSIGNMENT / "gomoku_ai.py"),
        "final_validation.py": _sha256(HERE),
        "search_optimization_ablation.py": _sha256(HERE.parent / "search_optimization_ablation.py"),
    }
    hash_integrity = final_hashes == manifest["sha256"]
    summary = summarize_fixed(records)
    summary["runner_hash_integrity"] = hash_integrity
    payload = {"manifest": manifest, "hash_integrity": hash_integrity,
               "fixture_count": len(fixtures), "record_count": len(records),
               "summary": summary, "records": records}
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    directory = output_root / f"fixed_{stamp}"
    suffix = 1
    while directory.exists():
        directory = output_root / f"fixed_{stamp}_{suffix}"
        suffix += 1
    directory.mkdir()
    (directory / "fixed_validation.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    with (directory / "fixed_validation.csv").open("w", newline="", encoding="utf-8") as stream:
        columns = sorted({key for row in records for key in row})
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in records:
            writer.writerow({key: json.dumps(value, ensure_ascii=False)
                             if isinstance(value, (dict, list)) else value
                             for key, value in row.items()})
    print(f"Result directory: {directory}")
    print(f"Records: {len(records)}; runner hash integrity: {hash_integrity}")
    return payload


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fast = sub.add_parser("fast", help="compare Fast Move Features OFF/ON")
    fast.add_argument("--rounds", type=int, default=3)
    fast.add_argument("--fixed-depth", type=int, default=2)
    fast.add_argument("--fixed-time", type=float, default=0.05)
    fast.add_argument("--depth-budget", type=float, default=2.0)
    fast.add_argument("--output-root", default=r"D:\大三上\人工智能\hw1\最终验证")
    fast.add_argument("--fixture-ids", nargs="*")
    fixed = sub.add_parser("fixed", help="fixed-position depth and completion panel")
    fixed.add_argument("--profiles", nargs="+", choices=tuple(PROFILE_SETTINGS),
                       default=["B0", "B1", "B2", "B3", "Final candidate"])
    fixed.add_argument("--depths", nargs="+", type=int, default=[1, 2, 3, 4])
    fixed.add_argument("--time-cap", type=float, default=0.25)
    fixed.add_argument("--output-root", default=r"D:\大三上\人工智能\hw1\最终验证")
    fixed.add_argument("--fixture-ids", nargs="*")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "fast":
        if args.rounds <= 0 or args.fixed_depth <= 0 or args.fixed_time <= 0 or args.depth_budget <= 0:
            raise SystemExit("rounds, depths and time budgets must be positive")
        payload = run_fast(args)
        return 0 if payload["summary"]["gate_pass"] else 1
    if args.command == "fixed":
        if args.time_cap <= 0 or not args.depths or any(depth <= 0 for depth in args.depths):
            raise SystemExit("time cap and requested depths must be positive")
        payload = run_fixed(args)
        return 0 if payload["hash_integrity"] else 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
