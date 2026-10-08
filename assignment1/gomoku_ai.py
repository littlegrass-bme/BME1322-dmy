"""Generalized connect-K AI. The protocol entry points are kept unchanged."""

import math
from time import perf_counter

NAME = "K-Window AlphaBeta"
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
MATE = 1e12
PN_FULL_R2_MIN_REMAINING_SECONDS = 0.02
PN_SHALLOW_R2_CANDIDATES = 2
MIN_ACTIVE_LINE_ORDINARY = 6


class SearchTimeout(Exception):
    """Internal control flow; never leaves get_move."""


class _Position:
    """A private copy with reversible, incremental K-window bookkeeping."""

    def __init__(self, ai, board):
        self.ai = ai
        if ai.enable_progressive_neighborhood:
            ai._ensure_progressive_neighborhoods()
        self.cells = [value for row in board for value in row]
        self.empty_count = self.cells.count(0)
        self.counts = [[0, 0, 0] for _ in ai.windows]
        self.wins = [None, {}, {}]  # empty cell -> number of K-1 windows
        self.neighbors = [0] * len(self.cells)
        self.neighbors_r1 = ([0] * len(self.cells)
                             if ai.enable_progressive_neighborhood else None)
        self.bits = [0, 0, 0]
        self.window_score = 0.0  # always black minus white
        self.active_line_counts = [0] * len(self.cells)
        self.window_active = [False] * len(ai.windows)
        self.active_mask = 0
        for cell, player in enumerate(self.cells):
            if cell % 32 == 0:
                ai._check_time()
            if player:
                self.bits[player] |= 1 << cell
                for wid in ai.cell_windows[cell]:
                    self.counts[wid][player] += 1
                for near in ai.neighborhoods[cell]:
                    self.neighbors[near] += 1
                if self.neighbors_r1 is not None:
                    for near in ai.neighborhoods_r1[cell]:
                        self.neighbors_r1[near] += 1
        for wid in range(len(ai.windows)):
            if wid % 32 == 0:
                ai._check_time()
            self.window_score += ai._window_value(self.counts[wid])
            self._change_threat(wid, 1)
            if self._is_active_window(self.counts[wid]):
                self.window_active[wid] = True
                for point in ai.windows[wid]:
                    before = self.active_line_counts[point]
                    self.active_line_counts[point] = before + 1
                    if before == 0:
                        self.active_mask |= 1 << point

    @staticmethod
    def _is_active_window(counts):
        return bool(counts[1]) != bool(counts[2])

    def _refresh_active(self, wid):
        new = self._is_active_window(self.counts[wid])
        old = self.window_active[wid]
        if new == old:
            return
        delta = 1 if new else -1
        self.window_active[wid] = new
        for cell in self.ai.windows[wid]:
            before = self.active_line_counts[cell]
            after = before + delta
            assert after >= 0
            self.active_line_counts[cell] = after
            if before == 0 and after > 0:
                self.active_mask |= 1 << cell
            elif before > 0 and after == 0:
                self.active_mask &= ~(1 << cell)

    def _change_threat(self, wid, delta):
        counts = self.counts[wid]
        for player in (1, 2):
            if counts[player] == self.ai.win_length - 1 and not counts[3 - player]:
                empty = next(c for c in self.ai.windows[wid] if not self.cells[c])
                refs = self.wins[player]
                updated = refs.get(empty, 0) + delta
                if updated:
                    refs[empty] = updated
                else:
                    refs.pop(empty, None)

    def put(self, cell, player):
        assert self.cells[cell] == 0
        for wid in self.ai.cell_windows[cell]:
            self._change_threat(wid, -1)
            self.window_score -= self.ai._window_value(self.counts[wid])
        self.cells[cell] = player
        self.bits[player] |= 1 << cell
        self.empty_count -= 1
        for near in self.ai.neighborhoods[cell]:
            self.neighbors[near] += 1
        if self.neighbors_r1 is not None:
            for near in self.ai.neighborhoods_r1[cell]:
                self.neighbors_r1[near] += 1
        for wid in self.ai.cell_windows[cell]:
            self.counts[wid][player] += 1
            self.window_score += self.ai._window_value(self.counts[wid])
            self._change_threat(wid, 1)
            self._refresh_active(wid)

    def undo(self, cell, player):
        assert self.cells[cell] == player
        for wid in self.ai.cell_windows[cell]:
            self._change_threat(wid, -1)
            self.window_score -= self.ai._window_value(self.counts[wid])
        self.cells[cell] = 0
        self.bits[player] &= ~(1 << cell)
        self.empty_count += 1
        for near in self.ai.neighborhoods[cell]:
            self.neighbors[near] -= 1
        if self.neighbors_r1 is not None:
            for near in self.ai.neighborhoods_r1[cell]:
                self.neighbors_r1[near] -= 1
        for wid in self.ai.cell_windows[cell]:
            self.counts[wid][player] -= 1
            self.window_score += self.ai._window_value(self.counts[wid])
            self._change_threat(wid, 1)
            self._refresh_active(wid)


class GomokuAI:
    def __init__(self, player_id, board_size, win_length):
        if player_id not in (1, 2) or not (3 <= win_length <= board_size):
            raise ValueError("Require player 1/2 and 3 <= K <= N")
        self.player_id = player_id
        self.board_size = board_size
        self.win_length = win_length
        self.radius = min(2, win_length - 1)
        self.candidate_limit = max(12, 2 * win_length + 4)
        self.enable_progressive_neighborhood = False
        self.use_fast_move_features = True
        self.use_history_ordering = False
        self._history_scores = {}
        self._killer_moves = {}
        self._root_pv_hint = None
        # Missing-stone powers avoid overflow for large K; terminal is separate.
        self.weights = [0.0] + [100000.0 * 0.25 ** (win_length - count)
                                for count in range(1, win_length + 1)]
        self.windows = []
        self.cell_windows = [[] for _ in range(board_size * board_size)]
        self.neighborhoods = []
        self.neighborhoods_r1 = None
        n, k = board_size, win_length
        for r in range(n):
            for c in range(n):
                cell = r * n + c
                self.neighborhoods.append(tuple(
                    rr * n + cc
                    for rr in range(max(0, r - self.radius), min(n, r + self.radius + 1))
                    for cc in range(max(0, c - self.radius), min(n, c + self.radius + 1))
                    if (rr, cc) != (r, c)))
                for dr, dc in DIRECTIONS:
                    if 0 <= r + (k - 1) * dr < n and 0 <= c + (k - 1) * dc < n:
                        window = tuple((r + i * dr) * n + c + i * dc for i in range(k))
                        wid = len(self.windows)
                        self.windows.append(window)
                        for point in window:
                            self.cell_windows[point].append(wid)
        self._deadline = float("inf")
        self.max_depth = 64
        self.use_tt = True
        self.use_threat_extension = True
        self.tt_limit = 50000
        self._tt = {}
        self.use_tt_depth_replacement = False
        self.use_pvs = False
        self.use_aspiration = False
        self.use_pn_shared_budget = False
        self.use_lmr = False
        self.enable_active_lines = False
        self._pn_strategy_id = None
        self.stats = {}

    def _ensure_progressive_neighborhoods(self):
        if self.neighborhoods_r1 is not None:
            return
        n = self.board_size
        self.neighborhoods_r1 = [
            tuple(rr * n + cc
                  for rr in range(max(0, r - 1), min(n, r + 2))
                  for cc in range(max(0, c - 1), min(n, c + 2))
                  if (rr, cc) != (r, c))
            for r in range(n) for c in range(n)]

    def configure(self, name):
        """Experiment switch; the required constructor and get_move stay fixed."""
        options = {
            "baseline": (False, False, False),
            "tt": (True, False, False),
            "tt_extension": (True, True, False),
            "B0": (False, False, False),
            "B1": (True, False, False),
            "B2": (True, True, False),
            "B3": (True, True, True),
            "active_lines": (True, True, False),
        }
        (self.use_tt, self.use_threat_extension,
         self.enable_progressive_neighborhood) = options[name]
        # Historical presets always use the reference feature path and legacy
        # PN budget, even when configuring an instance with newer defaults.
        self.use_fast_move_features = (name == "active_lines")
        self.use_pn_shared_budget = False
        self.enable_active_lines = (name == "active_lines")
        self._history_scores.clear()
        self._killer_moves.clear()
        self._root_pv_hint = None
        self._tt.clear()
        return self

    @property
    def enable_tt(self):
        return self.use_tt

    @enable_tt.setter
    def enable_tt(self, enabled):
        self.use_tt = bool(enabled)

    @property
    def enable_threat_extension(self):
        """Explicit configuration alias while retaining the original internal name."""
        return self.use_threat_extension

    @enable_threat_extension.setter
    def enable_threat_extension(self, enabled):
        self.use_threat_extension = bool(enabled)

    def check_win(self, board, row, col, player):
        """Four-direction >= K test; an empty/foreign origin never wins."""
        n = self.board_size
        if not (0 <= row < n and 0 <= col < n) or board[row][col] != player:
            return False
        for dr, dc in DIRECTIONS:
            length = 1
            for sign in (-1, 1):
                r, c = row + sign * dr, col + sign * dc
                while 0 <= r < n and 0 <= c < n and board[r][c] == player:
                    length += 1
                    r += sign * dr
                    c += sign * dc
            if length >= self.win_length:
                return True
        return False

    def _won_at(self, position, cell, player):
        return any(position.counts[wid][player] >= self.win_length
                   for wid in self.cell_windows[cell])

    def _center_distance(self, cell):
        r, c = divmod(cell, self.board_size)
        return abs(2 * r - self.board_size + 1) + abs(2 * c - self.board_size + 1)

    def _window_value(self, counts):
        if counts[1] and counts[2]:
            return 0.0
        return self.weights[counts[1]] - self.weights[counts[2]]

    @staticmethod
    def _threat_bonus(count):
        # Distinct winning cells, not overlapping windows with the same gap.
        if count >= 2:
            return 500000.0 + 20000.0 * count
        return 120000.0 if count else 0.0

    def evaluate(self, position, player):
        """Symmetric side-to-move score, bounded far below a proven win."""
        score = position.window_score
        score += self._threat_bonus(len(position.wins[1]))
        score -= self._threat_bonus(len(position.wins[2]))
        score = max(-1e9, min(1e9, score))
        return score if player == 1 else -score

    def _move_features(self, position, cell, player):
        if self.use_fast_move_features:
            return self._move_features_projected(position, cell, player)
        return self._move_features_simulated(position, cell, player)

    def _move_features_simulated(self, position, cell, player):
        """Reference implementation using a reversible simulated move."""
        before = self.evaluate(position, player)
        position.put(cell, player)
        try:
            threats = len(position.wins[player])
            potential = sum(position.counts[wid][player] == self.win_length - 2
                            and not position.counts[wid][3 - player]
                            for wid in self.cell_windows[cell])
            value = self.evaluate(position, player) - before
            return threats, potential, value
        finally:
            position.undo(cell, player)

    def _move_features_projected(self, position, cell, player):
        """Calculate the same features from the affected K-windows without mutation."""
        before = self.evaluate(position, player)
        windows = self.cell_windows[cell]

        # Match _Position.put's floating-point update sequence: remove every old
        # window score first, then add every projected score in cell_windows order.
        projected_window_score = position.window_score
        for wid in windows:
            projected_window_score -= self._window_value(position.counts[wid])

        potential = 0
        for wid in windows:
            counts = position.counts[wid]
            projected_counts = [counts[0], counts[1], counts[2]]
            projected_counts[player] += 1
            projected_window_score += self._window_value(projected_counts)
            if (projected_counts[player] == self.win_length - 2
                    and not projected_counts[3 - player]):
                potential += 1

        # _change_threat removes old references before the move and adds new
        # references after it. Aggregate only affected gap deltas; win maps stay
        # untouched, and distinct winning cells remain distinct regardless of
        # how many K-windows share each gap.
        threat_deltas = [{}, {}, {}]
        for wid in windows:
            counts = position.counts[wid]
            for side in (1, 2):
                if counts[side] == self.win_length - 1 and not counts[3 - side]:
                    gap = next(point for point in self.windows[wid]
                               if not position.cells[point])
                    threat_deltas[side][gap] = threat_deltas[side].get(gap, 0) - 1

        for wid in windows:
            counts = position.counts[wid]
            own_after = counts[player] + 1
            if own_after == self.win_length - 1 and not counts[3 - player]:
                gap = next(point for point in self.windows[wid]
                           if point != cell and not position.cells[point])
                threat_deltas[player][gap] = threat_deltas[player].get(gap, 0) + 1

        projected_threat_counts = [None, 0, 0]
        for side in (1, 2):
            count = len(position.wins[side])
            for gap, delta in threat_deltas[side].items():
                old_refs = position.wins[side].get(gap, 0)
                new_refs = old_refs + delta
                if new_refs < 0:
                    raise AssertionError("projected threat reference count became negative")
                if old_refs == 0 and new_refs > 0:
                    count += 1
                elif old_refs > 0 and new_refs == 0:
                    count -= 1
            projected_threat_counts[side] = count

        projected_score = projected_window_score
        projected_score += self._threat_bonus(projected_threat_counts[1])
        projected_score -= self._threat_bonus(projected_threat_counts[2])
        projected_score = max(-1e9, min(1e9, projected_score))
        after = projected_score if player == 1 else -projected_score
        return projected_threat_counts[player], potential, after - before

    def order_moves(self, position, moves, player, preferred=None):
        ranked = []
        for cell in moves:
            self._check_time()
            mine = self._move_features(position, cell, player)
            theirs = self._move_features(position, cell, 3 - player)
            rank = (cell in position.wins[player], cell in position.wins[3 - player],
                    mine[0] > 0, theirs[0] > 0, mine[0] >= 2, theirs[0] >= 2,
                    cell == preferred, mine[2] + 0.9 * theirs[2],
                    mine[1] + theirs[1], -self._center_distance(cell), -cell)
            ranked.append((rank, cell))
        ranked.sort(reverse=True)
        return [cell for _, cell in ranked]

    def generate_candidates(self, position, player, expanded=None, pn_strategy=None):
        """Local moves; every immediate win/block survives the ordinary cap."""
        if self.enable_active_lines:
            return self._generate_active_line_candidates(position, player)
        if self.enable_progressive_neighborhood:
            if self.board_size * self.board_size == position.empty_count:
                return [min(range(len(position.cells)), key=self._center_distance)]
            if self.stats is None:
                self.stats = {}
            if expanded is None:
                expanded = (self._deadline - perf_counter() >= PN_FULL_R2_MIN_REMAINING_SECONDS)
            return self._generate_progressive_candidates(position, player, expanded,
                                                         pn_strategy)[0]
        forced = set(position.wins[player]) | set(position.wins[3 - player])
        if position.empty_count == self.board_size * self.board_size:
            return [min(range(len(position.cells)), key=self._center_distance)]
        ordinary = []
        for cell, value in enumerate(position.cells):
            if cell % 32 == 0:
                self._check_time()
            if value == 0 and position.neighbors[cell] and cell not in forced:
                ordinary.append(cell)
        ordered = self.order_moves(position, sorted(forced) + ordinary, player)
        regular = [cell for cell in ordered if cell not in forced][:self.candidate_limit]
        kept = forced | set(regular)
        return [cell for cell in ordered if cell in kept]

    def _generate_active_line_candidates(self, position, player):
        """Line-based candidate search: incremental active K-window empty cells."""
        if position.empty_count == 0:
            return []
        if position.empty_count == self.board_size * self.board_size:
            return [min(range(len(position.cells)), key=self._center_distance)]

        forced = set(position.wins[player]) | set(position.wins[3 - player])
        mask = position.active_mask & ~(position.bits[1] | position.bits[2])
        active_cells = []
        while mask:
            lsb = mask & -mask
            active_cells.append(lsb.bit_length() - 1)
            mask ^= lsb

        ordinary = [cell for cell in active_cells if cell not in forced]
        stones_count = len(position.cells) - position.empty_count
        if stones_count <= 2 or len(ordinary) < MIN_ACTIVE_LINE_ORDINARY:
            existing = forced | set(ordinary)
            for cell, value in enumerate(position.cells):
                if cell % 32 == 0:
                    self._check_time()
                if value == 0 and position.neighbors[cell] and cell not in existing:
                    ordinary.append(cell)

        if not ordinary and not forced:
            fallback = min((c for c in range(len(position.cells)) if not position.cells[c]),
                           key=self._center_distance)
            ordinary.append(fallback)

        ordered = self.order_moves(position, sorted(forced) + ordinary, player)
        regular = [cell for cell in ordered if cell not in forced][:self.candidate_limit]
        kept = forced | set(regular)
        result = [cell for cell in ordered if cell in kept]
        if isinstance(self.stats, dict):
            self.stats["active_line_calls"] = self.stats.get("active_line_calls", 0) + 1
            self.stats["active_line_candidates"] = (
                self.stats.get("active_line_candidates", 0) + len(result))
        return result

    def _tactical_k2_cells(self, position, player):
        """Empty cells that complete a K-2 unblocked window creating a one-cell threat."""
        tactical = set()
        for cell, value in enumerate(position.cells):
            if value:
                continue
            if cell % 32 == 0:
                self._check_time()
            for wid in self.cell_windows[cell]:
                counts = position.counts[wid]
                if ((counts[player] == self.win_length - 2 and not counts[3 - player])
                        or (counts[3 - player] == self.win_length - 2 and not counts[player])):
                    tactical.add(cell)
                    break
        return tactical

    def _generate_progressive_candidates(self, position, player, expanded, pn_strategy=None):
        """Return tier-ordered PN candidates and the emitted per-tier counts."""
        forced = set(position.wins[player]) | set(position.wins[3 - player])
        tactical = set(forced) | self._tactical_k2_cells(position, player)
        tier1, tier2 = [], []
        for cell, value in enumerate(position.cells):
            if value or cell in tactical:
                continue
            if position.neighbors_r1[cell]:
                tier1.append(cell)
            elif position.neighbors[cell]:
                tier2.append(cell)
        ordered0 = self.order_moves(position, sorted(tactical), player) if tactical else []
        ordered1 = self.order_moves(position, tier1, player) if tier1 else []
        if self.use_pn_shared_budget:
            strategy = pn_strategy or self._pn_strategy_id or ("shared", "shallow")
            ordinary_limit = self.candidate_limit
            if strategy[1] == "shallow":
                r2_limit = min(ordinary_limit, ordinary_limit // 2)
            else:
                r2_limit = min(ordinary_limit, max(2, ordinary_limit // 4))
            r1_limit = ordinary_limit - r2_limit
            ordered2 = self.order_moves(position, tier2, player) if tier2 else []
            tier1 = ordered1[:r1_limit]
            tier2 = ordered2[:r2_limit]
            remaining = ordinary_limit - len(tier1) - len(tier2)
            if remaining and len(tier1) < r1_limit:
                extra = ordered2[len(tier2):len(tier2) + remaining]
                tier2.extend(extra)
                remaining -= len(extra)
            if remaining:
                tier1.extend(ordered1[len(tier1):len(tier1) + remaining])
                remaining = ordinary_limit - len(tier1) - len(tier2)
            if remaining:
                tier2.extend(ordered2[len(tier2):len(tier2) + remaining])
            # The shared policy always ranks the real R2 ring, independent of
            # the caller's remaining-time expansion hint.
            expanded = True
        else:
            tier1 = ordered1[:self.candidate_limit]
            if expanded:
                ordered2 = self.order_moves(position, tier2, player) if tier2 else []
                tier2 = ordered2[:self.candidate_limit]
            elif tier2:
                # Preserve a small outer-ring sample in shallow/low-budget layers
                # without spending time evaluating every R2 move first.
                stones = [cell for cell, value in enumerate(position.cells) if value]

                def quick_outer_rank(cell):
                    self._check_time()
                    row, col = divmod(cell, self.board_size)
                    near = min(max(abs(row - sr), abs(col - sc))
                               for stone in stones
                               for sr, sc in [divmod(stone, self.board_size)])
                    return near, self._center_distance(cell), cell

                tier2 = sorted(tier2, key=quick_outer_rank)[:PN_SHALLOW_R2_CANDIDATES]
        self.stats["pn_tier0_candidates"] = self.stats.get("pn_tier0_candidates", 0) + len(ordered0)
        self.stats["pn_tier1_candidates"] = self.stats.get("pn_tier1_candidates", 0) + len(tier1)
        self.stats["pn_tier2_candidates"] = self.stats.get("pn_tier2_candidates", 0) + len(tier2)
        return ordered0 + tier1 + tier2, (len(ordered0), len(tier1), len(tier2)), expanded

    def _pn_strategy_for_depth(self, depth):
        return ("shared", "shallow" if depth <= 2 else "deep")

    def _check_time(self):
        if perf_counter() >= self._deadline:
            raise SearchTimeout

    def _search_ordered_moves(self, position, moves, player, ply,
                              pv_move=None, tt_move=None):
        """Stable ordering hints over the already-retained candidate set."""
        if not self.use_history_ordering or len(moves) < 2:
            return list(moves)
        tactical = set(position.wins[player]) | set(position.wins[3 - player])
        for cell in moves:
            for wid in self.cell_windows[cell]:
                counts = position.counts[wid]
                if ((counts[player] == self.win_length - 2 and not counts[3 - player])
                        or (counts[3 - player] == self.win_length - 2 and not counts[player])):
                    tactical.add(cell)
                    break
        killers = self._killer_moves.get(ply, ())
        def category(cell):
            if cell in tactical:
                return 0
            if cell == pv_move:
                return 1
            if cell == tt_move:
                return 2
            if cell in killers:
                return 3
            return 4
        # Python's stable sort preserves the generator's order for equal history.
        return sorted(moves, key=lambda cell: (
            category(cell), -self._history_scores.get((player, cell), 0)))

    def _record_search_cutoff(self, cell, player, ply, depth):
        if not self.use_history_ordering:
            return
        killers = self._killer_moves.setdefault(ply, [])
        if cell in killers:
            killers.remove(cell)
        killers.insert(0, cell)
        del killers[2:]
        key = (player, cell)
        self._history_scores[key] = self._history_scores.get(key, 0) + max(1, depth) ** 2

    def _alphabeta(self, position, depth, alpha, beta, player, last_cell, ply,
                   extension_left=None):
        """Negamax: every returned value is from the current player's view."""
        self._check_time()
        self.stats["nodes"] += 1
        if last_cell is not None and self._won_at(position, last_cell, 3 - player):
            return -MATE + ply
        if not position.empty_count:
            return 0.0
        # These are proven one/two-ply results, even at the ordinary horizon.
        if position.wins[player]:
            return MATE - (ply + 1)
        blocks = position.wins[3 - player]
        if len(blocks) >= 2:
            # No own win and two distinct winning replies: one stone cannot block both.
            return -MATE + (ply + 2)
        if extension_left is None:
            extension_left = int(self.use_threat_extension)
        if depth <= 0:
            if extension_left and (position.wins[1] or position.wins[2]):
                depth = 1
                extension_left -= 1
                self.stats["extensions"] = self.stats.get("extensions", 0) + 1
            else:
                return self.evaluate(position, player)
        # Exact integer bitboards avoid hash collisions. Include extension budget
        # and root-relative ply so cached mate distances cannot change meaning.
        key = (position.bits[1], position.bits[2], player, extension_left, ply,
               self._pn_strategy_id)
        preferred = None
        if self.use_tt:
            entry = self._tt.get(key)
            if entry is not None:
                self.stats["tt_found"] = self.stats.get("tt_found", 0) + 1
                old_depth, score, bound, preferred = entry
                if old_depth >= depth:
                    self.stats["tt_hits"] = self.stats.get("tt_hits", 0) + 1
                    self.stats["tt_depth_qualified"] = self.stats.get("tt_depth_qualified", 0) + 1
                    if bound == "EXACT":
                        self.stats["tt_cutoffs"] = self.stats.get("tt_cutoffs", 0) + 1
                        return score
                    if bound == "LOWER":
                        alpha = max(alpha, score)
                    else:
                        beta = min(beta, score)
                    if alpha >= beta:
                        self.stats["tt_cutoffs"] = self.stats.get("tt_cutoffs", 0) + 1
                        return score
        window_alpha, window_beta = alpha, beta
        moves = list(blocks) if blocks else self.generate_candidates(position, player)
        if self.use_history_ordering:
            moves = self._search_ordered_moves(position, moves, player, ply,
                                               tt_move=preferred)
        else:
            # Preserve the original TT-only ordering when the new option is off.
            if preferred in moves:
                moves.remove(preferred)
                moves.insert(0, preferred)
        # Count a hint whenever it was retained and considered for ordering,
        # even when a higher-priority forced/PV move remains ahead of it.
        if self.use_tt and preferred in moves:
            self.stats["tt_ordering"] = self.stats.get("tt_ordering", 0) + 1
        lmr_tactical = set()
        lmr_context = (self.use_lmr and depth >= 4 and not position.wins[player]
                       and not position.wins[3 - player])
        if lmr_context:
            lmr_tactical = set(position.wins[1]) | set(position.wins[2])
            for candidate in moves:
                for wid in self.cell_windows[candidate]:
                    self._check_time()
                    counts = position.counts[wid]
                    if ((counts[player] == self.win_length - 2 and not counts[3 - player])
                            or (counts[3 - player] == self.win_length - 2 and not counts[player])):
                        lmr_tactical.add(candidate)
                        break
        best = -float("inf")
        best_cell = moves[0]
        for move_index, cell in enumerate(moves):
            self._check_time()
            position.put(cell, player)
            try:
                lmr_eligible = (lmr_context and move_index >= 4 and math.isfinite(alpha)
                                and cell not in lmr_tactical and cell != preferred
                                and cell != self._root_pv_hint)
                if lmr_eligible:
                    narrow = math.nextafter(alpha, math.inf)
                elif self.use_pvs and move_index > 0 and math.isfinite(alpha):
                    narrow = math.nextafter(alpha, math.inf)
                else:
                    narrow = beta
                if lmr_eligible and narrow < beta:
                    self.stats["lmr_reductions"] = self.stats.get("lmr_reductions", 0) + 1
                    value = -self._alphabeta(position, depth - 2, -narrow, -alpha,
                                            3 - player, cell, ply + 1, extension_left)
                    if value > alpha:
                        self.stats["lmr_researches"] = self.stats.get("lmr_researches", 0) + 1
                        value = -self._alphabeta(position, depth - 1, -beta, -alpha,
                                                3 - player, cell, ply + 1, extension_left)
                elif narrow < beta:
                    self.stats["pvs_scouts"] = self.stats.get("pvs_scouts", 0) + 1
                    value = -self._alphabeta(position, depth - 1, -narrow, -alpha,
                                            3 - player, cell, ply + 1, extension_left)
                    if alpha < value < beta:
                        self.stats["pvs_researches"] = self.stats.get("pvs_researches", 0) + 1
                        value = -self._alphabeta(position, depth - 1, -beta, -alpha,
                                                3 - player, cell, ply + 1, extension_left)
                else:
                    value = -self._alphabeta(position, depth - 1, -beta, -alpha,
                                            3 - player, cell, ply + 1, extension_left)
            finally:
                position.undo(cell, player)
            if value > best:
                best, best_cell = value, cell
            alpha = max(alpha, value)
            if alpha >= beta:
                self.stats["cutoffs"] += 1
                self._record_search_cutoff(cell, player, ply, depth)
                break
        if self.use_tt:
            bound = "UPPER" if best <= window_alpha else "LOWER" if best >= window_beta else "EXACT"
            old_entry = self._tt.get(key)
            should_store = (old_entry is None or not self.use_tt_depth_replacement
                            or depth >= old_entry[0])
            if should_store and (old_entry is not None or len(self._tt) < self.tt_limit):
                self._tt[key] = (depth, best, bound, best_cell)
                self.stats["tt_stores"] = self.stats.get("tt_stores", 0) + 1
        return best

    def _search_root(self, position, depth, moves, alpha=-float("inf"), beta=float("inf")):
        if self.use_history_ordering:
            moves = self._search_ordered_moves(position, moves, self.player_id, 0,
                                               pv_move=self._root_pv_hint)
        noise = self.weights[2] if depth % 2 == 0 and depth >= 4 else 0.0
        best_cell, best_score = moves[0], -float("inf")
        for move_index, cell in enumerate(moves):
            self._check_time()
            position.put(cell, self.player_id)
            try:
                if self.use_pvs and move_index > 0 and math.isfinite(alpha):
                    narrow = math.nextafter(alpha, math.inf)
                else:
                    narrow = beta
                if narrow < beta:
                    self.stats["pvs_scouts"] = self.stats.get("pvs_scouts", 0) + 1
                    value = -self._alphabeta(position, depth - 1, -narrow, -alpha,
                                            3 - self.player_id, cell, 1,
                                            int(self.use_threat_extension))
                    if alpha < value < beta:
                        self.stats["pvs_researches"] = self.stats.get("pvs_researches", 0) + 1
                        value = -self._alphabeta(position, depth - 1, -beta, -alpha,
                                                3 - self.player_id, cell, 1,
                                                int(self.use_threat_extension))
                else:
                    value = -self._alphabeta(position, depth - 1, -beta, -alpha,
                                            3 - self.player_id, cell, 1,
                                            int(self.use_threat_extension))
            finally:
                position.undo(cell, self.player_id)
            if move_index == 0:
                best_score, best_cell = value, cell
            elif value > best_score + (noise if best_score > -MATE / 2 and value < MATE / 2 else 0.0):
                best_score, best_cell = value, cell
            alpha = max(alpha, value)
            if alpha >= beta:
                # A finite root beta is an aspiration fail-high. Stop here so
                # the caller widens the window before considering later moves.
                break
        return best_cell, best_score

    def _iterative_deepening(self, position, moves, fallback):
        best_cell = fallback
        previous_score = None
        for depth in range(1, min(self.max_depth, position.empty_count) + 1):
            try:
                self._check_time()
                if self.enable_progressive_neighborhood and not self.enable_active_lines:
                    if self.use_pn_shared_budget:
                        self._pn_strategy_id = self._pn_strategy_for_depth(depth)
                        moves, _, _ = self._generate_progressive_candidates(
                            position, self.player_id, expanded=True,
                            pn_strategy=self._pn_strategy_id)
                        expanded = True
                    else:
                        self._pn_strategy_id = None
                        remaining = self._deadline - perf_counter()
                        expanded = remaining >= PN_FULL_R2_MIN_REMAINING_SECONDS
                        moves, _, _ = self._generate_progressive_candidates(position, self.player_id, expanded)
                    if expanded:
                        layers = self.stats.setdefault("pn_expanded_layers", [])
                        layers.append(depth)
                if (self.use_aspiration and depth >= 2 and previous_score is not None
                        and abs(previous_score) < MATE / 2):
                    delta = max(1000.0, 0.25 * abs(previous_score))
                    if delta < MATE / 2:
                        lower, upper = previous_score - delta, previous_score + delta
                        while True:
                            self._check_time()
                            cell, score = self._search_root(position, depth, moves, lower, upper)
                            if score <= lower:
                                self.stats["aspiration_fail_low"] = self.stats.get("aspiration_fail_low", 0) + 1
                            elif score >= upper:
                                self.stats["aspiration_fail_high"] = self.stats.get("aspiration_fail_high", 0) + 1
                            else:
                                break
                            self.stats["aspiration_researches"] = self.stats.get("aspiration_researches", 0) + 1
                            delta *= 2.0
                            if delta >= MATE / 2:
                                cell, score = self._search_root(position, depth, moves)
                                break
                            lower, upper = previous_score - delta, previous_score + delta
                    else:
                        cell, score = self._search_root(position, depth, moves)
                else:
                    cell, score = self._search_root(position, depth, moves)
                self._check_time()
            except SearchTimeout:
                self.stats["timed_out"] = True
                break
            # Publish only after the entire root iteration has completed.
            best_cell = cell
            self.stats["depth"] = depth
            self.stats["score"] = score
            previous_score = score
            self._root_pv_hint = best_cell
            moves = [cell] + [move for move in moves if move != cell]
            if abs(score) > MATE / 2:
                break
        return best_cell

    def get_move(self, board, last_opponent_move, time_limit):
        start = perf_counter()
        self.stats = {"nodes": 0, "cutoffs": 0, "depth": 0, "timed_out": False,
                      "tt_found": 0, "tt_ordering": 0, "tt_depth_qualified": 0,
                      "tt_cutoffs": 0, "tt_hits": 0, "tt_stores": 0, "extensions": 0,
                      "pvs_scouts": 0, "pvs_researches": 0,
                      "aspiration_fail_low": 0, "aspiration_fail_high": 0,
                      "aspiration_researches": 0,
                      "lmr_reductions": 0, "lmr_researches": 0}
        if self.enable_progressive_neighborhood:
            self.stats.update({"pn_tier0_candidates": 0, "pn_tier1_candidates": 0,
                               "pn_tier2_candidates": 0, "pn_expanded_layers": []})
        if self.enable_active_lines:
            self.stats.update({"active_line_calls": 0, "active_line_candidates": 0})
        self._tt.clear()  # no cross-turn values or cross-game memory
        self._pn_strategy_id = (("shared", "shallow")
                                if self.enable_progressive_neighborhood
                                and self.use_pn_shared_budget else None)
        self._history_scores.clear()
        self._killer_moves.clear()
        self._root_pv_hint = None
        # Establish a legal fallback before any window construction or sorting.
        n = self.board_size
        center = (n // 2, n // 2)
        fallback = center if board[center[0]][center[1]] == 0 else next(
            ((r, c) for r in range(n) for c in range(n) if board[r][c] == 0), (-1, -1))
        if fallback == (-1, -1):
            # A full board has no legal move; the game engine stops before calling.
            return fallback
        self._deadline = start + max(0.0, float(time_limit)) * 0.85
        try:
            if time_limit <= 0.002:
                return fallback
            position = _Position(self, board)
            if position.wins[self.player_id]:
                return divmod(min(position.wins[self.player_id]), n)
            if position.wins[3 - self.player_id]:
                return divmod(min(position.wins[3 - self.player_id]), n)
            # A first move needs no search; symmetry permits the central cell.
            if position.empty_count == n * n:
                return fallback
            moves = self.generate_candidates(position, self.player_id)
            fallback = divmod(moves[0], n)
            cell = self._iterative_deepening(position, moves, moves[0])
            return divmod(cell, n)
        except SearchTimeout:
            self.stats["timed_out"] = True
            return fallback
        finally:
            self.stats["elapsed"] = perf_counter() - start
            self._deadline = float("inf")
