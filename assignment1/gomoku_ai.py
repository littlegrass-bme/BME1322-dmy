"""Generalized connect-K AI. The protocol entry points are kept unchanged."""

from time import perf_counter
from pathlib import Path

NAME = "K-Window AlphaBeta"
DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
MATE = 1e12
PN_FULL_R2_MIN_REMAINING_SECONDS = 0.02
PN_SHALLOW_R2_CANDIDATES = 2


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
        self.enable_opening_book = False
        self.opening_book_path = Path(__file__).resolve().parent / "experiments" / "opening_book_15_5.json.gz"
        self._opening_book = None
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
            "baseline": (False, False, False, False),
            "tt": (True, False, False, False),
            "tt_extension": (True, True, False, False),
            "B0": (False, False, False, False),
            "B1": (True, False, False, False),
            "B2": (True, True, False, False),
            "B3": (True, True, True, False),
            "B4": (True, True, True, True),
        }
        (self.use_tt, self.use_threat_extension,
         self.enable_progressive_neighborhood, self.enable_opening_book) = options[name]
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

    def _lookup_opening_book(self, board):
        """Lazy optional import/load; any unavailable or invalid book is a miss."""
        started = perf_counter()
        self.stats["book_lookups"] = self.stats.get("book_lookups", 0) + 1
        try:
            if self._opening_book is None:
                try:
                    from opening_book import OpeningBook
                except Exception:
                    return None
                self._opening_book = OpeningBook(self.opening_book_path)
            result = self._opening_book.lookup(
                board, self.player_id, self.board_size, self.win_length)
            if result is not None:
                self.stats["book_hits"] = self.stats.get("book_hits", 0) + 1
                return result[0]
            return None
        finally:
            self.stats["book_lookup_seconds"] = (
                self.stats.get("book_lookup_seconds", 0.0) + perf_counter() - started)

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

    def generate_candidates(self, position, player, expanded=None):
        """Local moves; every immediate win/block survives the ordinary cap."""
        if self.enable_progressive_neighborhood:
            if self.board_size * self.board_size == position.empty_count:
                return [min(range(len(position.cells)), key=self._center_distance)]
            if self.stats is None:
                self.stats = {}
            if expanded is None:
                expanded = (self._deadline - perf_counter() >= PN_FULL_R2_MIN_REMAINING_SECONDS)
            return self._generate_progressive_candidates(position, player, expanded)[0]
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

    def _generate_progressive_candidates(self, position, player, expanded):
        """Return tier-ordered PN candidates and the emitted per-tier counts."""
        forced = set(position.wins[player]) | set(position.wins[3 - player])
        tactical = set(forced)
        # A move completing a K-2 window creates an immediate one-cell threat.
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

    def _check_time(self):
        if perf_counter() >= self._deadline:
            raise SearchTimeout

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
        key = (position.bits[1], position.bits[2], player, extension_left, ply)
        preferred = None
        if self.use_tt:
            entry = self._tt.get(key)
            if entry is not None:
                old_depth, score, bound, preferred = entry
                if old_depth >= depth:
                    self.stats["tt_hits"] = self.stats.get("tt_hits", 0) + 1
                    if bound == "EXACT":
                        return score
                    if bound == "LOWER":
                        alpha = max(alpha, score)
                    else:
                        beta = min(beta, score)
                    if alpha >= beta:
                        return score
        window_alpha, window_beta = alpha, beta
        moves = list(blocks) if blocks else self.generate_candidates(position, player)
        # A TT hint only reorders retained moves; it never changes the candidate set.
        if preferred in moves:
            moves.remove(preferred)
            moves.insert(0, preferred)
        best = -float("inf")
        best_cell = moves[0]
        for cell in moves:
            self._check_time()
            position.put(cell, player)
            try:
                value = -self._alphabeta(position, depth - 1, -beta, -alpha,
                                        3 - player, cell, ply + 1, extension_left)
            finally:
                position.undo(cell, player)
            if value > best:
                best, best_cell = value, cell
            alpha = max(alpha, value)
            if alpha >= beta:
                self.stats["cutoffs"] += 1
                break
        if self.use_tt:
            bound = "UPPER" if best <= window_alpha else "LOWER" if best >= window_beta else "EXACT"
            if key in self._tt or len(self._tt) < self.tt_limit:
                self._tt[key] = (depth, best, bound, best_cell)
                self.stats["tt_stores"] = self.stats.get("tt_stores", 0) + 1
        return best

    def _search_root(self, position, depth, moves):
        alpha, beta = -float("inf"), float("inf")
        best_cell, best_score = moves[0], -float("inf")
        for cell in moves:
            self._check_time()
            position.put(cell, self.player_id)
            try:
                value = -self._alphabeta(position, depth - 1, -beta, -alpha,
                                        3 - self.player_id, cell, 1,
                                        int(self.use_threat_extension))
            finally:
                position.undo(cell, self.player_id)
            if value > best_score:
                best_score, best_cell = value, cell
            alpha = max(alpha, value)
        return best_cell, best_score

    def _iterative_deepening(self, position, moves, fallback):
        best_cell = fallback
        for depth in range(1, min(self.max_depth, position.empty_count) + 1):
            try:
                self._check_time()
                if self.enable_progressive_neighborhood:
                    remaining = self._deadline - perf_counter()
                    expanded = remaining >= PN_FULL_R2_MIN_REMAINING_SECONDS
                    moves, _, _ = self._generate_progressive_candidates(position, self.player_id, expanded)
                    if expanded:
                        layers = self.stats.setdefault("pn_expanded_layers", [])
                        layers.append(depth)
                cell, score = self._search_root(position, depth, moves)
                self._check_time()
            except SearchTimeout:
                self.stats["timed_out"] = True
                break
            # Publish only after the entire root iteration has completed.
            best_cell = cell
            self.stats["depth"] = depth
            self.stats["score"] = score
            moves = [cell] + [move for move in moves if move != cell]
            if abs(score) > MATE / 2:
                break
        return best_cell

    def get_move(self, board, last_opponent_move, time_limit):
        start = perf_counter()
        self.stats = {"nodes": 0, "cutoffs": 0, "depth": 0, "timed_out": False,
                      "tt_hits": 0, "tt_stores": 0, "extensions": 0,
                      "book_lookups": 0, "book_hits": 0, "book_lookup_seconds": 0.0}
        if self.enable_progressive_neighborhood:
            self.stats.update({"pn_tier0_candidates": 0, "pn_tier1_candidates": 0,
                               "pn_tier2_candidates": 0, "pn_expanded_layers": []})
        self._tt.clear()  # no cross-turn values or cross-game memory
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
            # The book is advisory only: proven immediate tactics always win.
            if self.enable_opening_book and n * n - position.empty_count <= 6:
                book_move = self._lookup_opening_book(board)
                if book_move is not None:
                    return book_move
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
