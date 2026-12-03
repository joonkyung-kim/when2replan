"""
    Coordination by cell reservations, after PIBT / Causal-PIBT (Okumura et al.), for when2replan's robots

    The robots do not share times. The free space of the 16 pillar map is cut by the pillars' edges into squares
    (between four pillars, and along the map's border) and gaps (between two pillars, 2.1 m long). The squares are the
    cells that are reserved; a gap is only a passage between two squares:
    - A robot holds the square it is in. It asks for the next squares of its path, and gets a square no other robot
      holds. It may be in a gap only while it holds the squares at both ends, so the squares of two robots always have
      a gap (2.1 m) between them. DWA's reference path ends HOLD_MARGIN before the first gap or square the robot may
      not enter, and the robot waits there. A square behind the robot is released when the robot is in another square.
    - Priority: robot 0 the highest (PIBT's priority grows by one per step for every robot that is not at its goal, so
      the order of the robots stays the same until one arrives, and an arrived robot stops asking).
      The squares are granted in the order of the priorities.
    - Priority inheritance, as a detour: when a robot asks for a square held by a robot of lower priority that is in
      it and cannot move on, the lower robot moves to a free neighbor square (the closest to its goal, not on the paths
      of the robots of higher priority if possible) and comes back to its path after the other has passed. A square a
      lower robot reserved ahead but is still far from is taken from it.

    The decisions of a simulator step are made once, from the positions of that step and the paths of the step before,
    so that they do not depend on the order the robot threads compute in.
    Used by experiments/token_replan.py (--coordination cells).
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np

Cell = Tuple[int, int]
# bands of the 16 pillar map (maps/sixteen_pillar): pillars are 2.1 m squares, x 2.1-4.2, 8.3-10.4, ... y 2.2-4.3, ...
# band index even: free band, odd: the band of a pillar row / column. (even, even): square, one odd: gap, both: pillar
X_EDGES = (0.0, 2.1, 4.2, 8.3, 10.4, 14.5, 16.6, 20.7, 22.8, 25.0)
Y_EDGES = (0.0, 2.2, 4.3, 8.4, 10.5, 14.6, 16.7, 20.8, 22.9, 25.0)
HOLD_MARGIN = 1.2  # [m] the robot's center stops this far before a gap or a square it may not enter
LOOKAHEAD = 3.0  # [m] a square is asked for when the path leaves the held squares this close ahead
STEAL_DIST = 4.2  # [m] a square reserved ahead is taken from a lower robot at least this far from it (it can stop)
ARRIVE_DIST = 0.5  # [m] a detour ends this close to the center of its square
SWAP_DELAY = 30  # [steps] 3 s, see CellCoordinator
TURN_STEPS = 10  # [steps] trigger: one replanning turn per second (a plan takes 0.9 s), so one robot decides at a time
CLAIM_DIST = 6.0  # [m] claims: the squares another robot's route needs this close ahead of it count as taken
PUSH_HORIZON = 8.0  # [m] push_replan: the squares of the pushing robot's route this close ahead are kept free for it
RETRY_STEPS = 30  # [steps] trigger: a robot still refused the same square gets another turn after 3 s


def band_cell(pos) -> Cell:
    i = int(np.clip(np.searchsorted(X_EDGES, pos[0], side="right") - 1, 0, 8))
    j = int(np.clip(np.searchsorted(Y_EDGES, pos[1], side="right") - 1, 0, 8))
    return i, j


def is_square(cell: Cell) -> bool:
    return cell[0] % 2 == 0 and cell[1] % 2 == 0


def gap_ends(cell: Cell) -> Optional[Tuple[Cell, Cell]]:
    """
    The two squares a gap connects, None for a square or a pillar
    """
    i, j = cell
    if i % 2 == 1 and j % 2 == 0:
        return (i - 1, j), (i + 1, j)
    if i % 2 == 0 and j % 2 == 1:
        return (i, j - 1), (i, j + 1)
    return None


def center(cell: Cell) -> np.ndarray:
    i, j = cell
    return np.array([(X_EDGES[i] + X_EDGES[i + 1]) / 2, (Y_EDGES[j] + Y_EDGES[j + 1]) / 2])


def rect_dist(pos, cell: Cell) -> float:
    """
    Distance from a point to the rectangle of a cell, 0 inside
    """
    i, j = cell
    dx = max(X_EDGES[i] - pos[0], 0.0, pos[0] - X_EDGES[i + 1])
    dy = max(Y_EDGES[j] - pos[1], 0.0, pos[1] - Y_EDGES[j + 1])
    return float(np.hypot(dx, dy))


def neighbors(square: Cell) -> List[Cell]:
    i, j = square
    return [c for c in ((i + 2, j), (i - 2, j), (i, j + 2), (i, j - 2)) if 0 <= c[0] < 9 and 0 <= c[1] < 9]


def square_distances(goal: Cell) -> Dict[Cell, int]:
    dist = {goal: 0}
    queue = deque([goal])
    while queue:
        u = queue.popleft()
        for v in neighbors(u):
            if v not in dist:
                dist[v] = dist[u] + 1
                queue.append(v)
    return dist


def needed(cell: Cell) -> List[Cell]:
    """
    The squares a robot holds to be in a band cell: the square itself, or both ends of a gap
    """
    if is_square(cell):
        return [cell]
    ends = gap_ends(cell)
    return list(ends) if ends is not None else []


def nearest_square(pos) -> Cell:
    cell = band_cell(pos)
    squares = needed(cell)
    if not squares:  # inside a pillar's band, not expected
        squares = [(cell[0] - 1, cell[1] - 1)]
    return min(squares, key=lambda c: rect_dist(pos, c))


def route_of(path: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """
    What the robot will drive: the straight line from where it is to the nearest point of its path (a robot that made
    room for another is off its path), then the path from there on
    """
    nearest = int(np.argmin(np.linalg.norm(path - pos, axis=1)))
    gap = float(np.linalg.norm(path[nearest] - pos))
    lead = np.linspace(pos, path[nearest], max(int(gap / 0.1), 1) + 1)[:-1]
    return np.concatenate((lead, path[nearest:]))


def path_cells(path: np.ndarray, pos: np.ndarray):
    """
    The band cells (squares and gaps) of the robot's route (route_of)
    :return: the route, [(cell, arc length of its first point from the robot)]
    """
    route = route_of(path, pos)
    arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))))
    cells = []
    for k, point in enumerate(route):
        cell = band_cell(point)
        if not cells or cells[-1][0] != cell:
            cells.append((cell, float(arc[k])))
    return route, cells


class CellCoordinator:
    """
    The reservations, shared by the robot threads (only one thread computes at a time)
    """

    def __init__(self, num_robots: int, dynamic: bool = False, trigger: bool = False, push_replan: bool = False,
                 claims: bool = False, latency_steps: int = TURN_STEPS - 1) -> None:
        """
        :param push_replan: (with trigger) a pushed robot does not go to a neighbor square and back: it gets a turn
            ("pushed") and replans to its goal around the squares of the pushing robot and the squares the others hold
            (push_block). Without such a path it makes room as before (fallback)
        :param claims: the squares the other robots are about to ask for (CLAIM_DIST) count as taken in D and in the
            planner's second candidate (taken_by_others)
        :param latency_steps: steps between a request for a path and its use (9, or 0: used in the next step)
        :param trigger: replanning turns (take_turn): when a robot is refused a square it asked for, it gets a turn
            to decide between waiting and another path. One turn per TURN_STEPS, to the refused robot of the highest
            priority; again for the same square only after RETRY_STEPS. A robot that made room for another gets a
            turn when its detour ends (it is off its path), and replans in it
        :param dynamic: the priorities follow the delays: a robot that has waited (for a square, or on a detour)
            SWAP_DELAY longer than the robot just above it moves above it. Checked once per second, and not while a
            detour is going on (the two robots would push each other in turn)
        """
        self.num_robots = num_robots
        self.dynamic = dynamic
        self.order = list(range(num_robots))  # the robots from the highest priority down
        self.delay = [0] * num_robots  # steps waited or on a detour
        self.order_log: List[tuple] = []  # (step, order) whenever the order changes
        self._goal_dist: List[Dict[Cell, int]] = [{} for _ in range(num_robots)]
        self._calls = [0] * num_robots
        self._step = 0
        self._paths: List[Optional[np.ndarray]] = [None] * num_robots  # the global paths, of the step before
        self.holds: List[List[Cell]] = [[] for _ in range(num_robots)]
        self.detour: List[Optional[Cell]] = [None] * num_robots
        self.waiting = [False] * num_robots
        self.done = [False] * num_robots
        self.positions: List[Optional[np.ndarray]] = [None] * num_robots
        self.frames: List[dict] = []  # per step: positions, holds, detours, waiting, pushes
        self.stats = dict(wait_steps=[0] * num_robots, detours=[0] * num_robots, steals=0, intrusions=0, stuck=0)
        self.path_log: List[tuple] = []  # (step, robot, path (M, 2)) whenever a robot's global path changes
        self.trigger = trigger
        self.push_replan = push_replan and trigger
        self.claims = claims
        self.turn_steps = max(latency_steps + 1, 2)  # the next robot decides when the path of the last is known
        self._push_cooldown = max(latency_steps + 3, 10)  # not again while the robot turns to its new path
        self._push_step = [-10 ** 6] * num_robots  # step of the robot's last "pushed" turn
        self._push_block: List[set] = [set() for _ in range(num_robots)]
        self._fallback: List[Optional[int]] = [None] * num_robots  # step the pushed replan failed in
        self.stats_push = dict(replans=0, fallbacks=0)
        self.refused: List[Optional[Cell]] = [None] * num_robots  # the square the robot was refused in this step
        self.turn_log: List[tuple] = []  # (step, robot, square) of every turn given
        self._turns: List[Optional[Tuple[int, str]]] = [None] * num_robots  # (step, reason) of a turn not taken yet
        self._off_path = [False] * num_robots  # back from a detour, no turn yet
        self._turn_step = -TURN_STEPS
        self._turn_of: List[Tuple[Optional[Cell], int]] = [(None, -RETRY_STEPS)] * num_robots  # square, step

    def take_turn(self, robot_id: int) -> Optional[str]:
        """
        Once for the robot that was given a replanning turn, in the step after the turn was given (the same whatever
        the order the robot threads run in): "refused" (a square) or "detour" (back from one), None without a turn
        """
        turn = self._turns[robot_id]
        if turn is None or turn[0] > self._calls[robot_id]:
            return None
        self._turns[robot_id] = None
        return turn[1]

    def push_block(self, robot_id: int) -> set:
        """
        The squares the path of a "pushed" turn keeps out of
        """
        return set(self._push_block[robot_id])

    def push_failed(self, robot_id: int) -> None:
        """
        No path around push_block: the robot makes room in a neighbor square, from the step after this one
        """
        self._fallback[robot_id] = self._calls[robot_id] + 1
        self.stats_push["fallbacks"] += 1

    # --- called by each robot at every simulator step
    def update(self, robot_id: int, pos: np.ndarray, others: Dict[int, np.ndarray], path: Optional[np.ndarray],
               goal: np.ndarray):
        """
        :param path: the robot's global path (N, 2), None without one
        :return: the reference path DWA follows in this step (1, M, 2) or None for the path as it is
        """
        self._calls[robot_id] += 1
        if not self._goal_dist[robot_id]:
            self._goal_dist[robot_id] = square_distances(nearest_square(goal))
        if self._calls[robot_id] > self._step:  # the first robot of a new step decides for all
            self._step = self._calls[robot_id]
            positions = dict(others)
            positions[robot_id] = np.asarray(pos, dtype=float)
            self._tick(positions)
        old = self._paths[robot_id]
        self._paths[robot_id] = None if path is None else np.array(path, dtype=float)
        if path is not None and (old is None or old.shape != self._paths[robot_id].shape
                                 or not np.array_equal(old, self._paths[robot_id])):
            self.path_log.append((self._step, robot_id, np.round(self._paths[robot_id][::3], 2)))
        return self._reference(robot_id, np.asarray(pos, dtype=float), path)

    def rank(self, r: int) -> int:
        return self.order.index(r)

    def holder(self, cell: Cell, but: int = -1) -> Optional[int]:
        return next((r for r in range(self.num_robots) if r != but and cell in self.holds[r]), None)

    def _wants(self, r: int, pos: np.ndarray) -> List[Cell]:
        """
        The squares robot r asks for, in order: its detour square, or the squares its path needs within LOOKAHEAD
        """
        if self.detour[r] is not None:
            return [self.detour[r]]
        if self._paths[r] is None or self.done[r]:
            return []
        _, cells = path_cells(self._paths[r], pos)
        wants: List[Cell] = []
        for cell, arc in cells:
            if arc > LOOKAHEAD:
                break
            for square in needed(cell):
                if square not in wants:
                    wants.append(square)
        return wants

    def _tick(self, positions: Dict[int, np.ndarray]) -> None:
        n = self.num_robots
        for r in range(n):
            if r in positions:
                self.positions[r] = positions[r]
        if any(p is None for p in self.positions):
            return  # before the first exchange of the states
        positions = {r: self.positions[r] for r in range(n)}
        if self.dynamic and self._step % 10 == 0 and all(d is None for d in self.detour):
            before = list(self.order)
            for k in range(n - 1):  # one pass from the top: a robot can move up one place per second
                above, below = self.order[k], self.order[k + 1]
                if not self.done[below] and (self.done[above] or self.delay[below] - self.delay[above] >= SWAP_DELAY):
                    self.order[k], self.order[k + 1] = below, above
            if self.order != before:
                self.order_log.append((self._step, list(self.order)))
        current = [band_cell(positions[r]) for r in range(n)]
        here = [needed(current[r]) for r in range(n)]  # the squares the robot's position needs
        # a detour ends when the robot is at the center of its detour square
        for r in range(n):
            if self.detour[r] is not None and current[r] == self.detour[r]:
                if np.linalg.norm(positions[r] - center(current[r])) < ARRIVE_DIST:
                    self.detour[r] = None
                    self._off_path[r] = True
        wants = [self._wants(r, positions[r]) for r in range(n)]
        # hold the squares of the position, release the squares behind
        for r in range(n):
            for square in here[r]:
                if square not in self.holds[r]:
                    if self.holder(square, but=r) is not None:
                        self.stats["intrusions"] += 1
                    self.holds[r].append(square)
            self.holds[r] = [c for c in self.holds[r] if c in here[r] or c in wants[r]]
        # grant in the order of the priorities
        pushes = []
        self.waiting = [False] * n
        self.refused = [None] * n
        for r in self.order:
            if self.done[r]:
                continue
            for square in wants[r]:
                if square in self.holds[r]:
                    continue
                h = self.holder(square, but=r)
                if h is None:
                    self.holds[r].append(square)
                    continue
                self.waiting[r] = True
                self.refused[r] = square
                if self.rank(h) > self.rank(r) and not self.done[h]:  # a robot of lower priority holds it
                    if square not in here[h]:
                        if rect_dist(positions[h], square) >= STEAL_DIST:
                            self.holds[h].remove(square)  # reserved ahead and still far: taken
                            self.holds[r].append(square)
                            self.stats["steals"] += 1
                            self.waiting[r] = False
                            self.refused[r] = None
                            continue
                    elif self.detour[h] is None and current[h] == square:
                        pushes.append((r, h, square))
                break
        # a pushed robot that cannot move on makes room
        push_requests = []
        for r, h, square in pushes:
            ahead = [c for c in wants[h] if c != square]
            if ahead and all(c in self.holds[h] for c in ahead):  # it has its next square, it is leaving
                continue
            if self.push_replan:
                if ahead and ahead[0] in self.holds[h]:  # its path leaves the square and it has the next one
                    continue
                failed = self._fallback[h] is not None and self._fallback[h] < self._step
                if not failed:
                    if self._step - self._push_step[h] >= self._push_cooldown and self._turns[h] is None:
                        push_requests.append((r, h))
                    continue
                self._fallback[h] = None
            avoid = set()  # what the robots of higher priority hold or ask for
            for q in self.order[: self.rank(h)]:
                avoid |= set(self.holds[q]) | set(wants[q])
            free = [c for c in neighbors(square) if self.holder(c, but=h) is None]
            if not free:
                self.stats["stuck"] += 1
                continue
            free.sort(key=lambda c: (c in avoid, self._goal_dist[h].get(c, 99), c))
            self.detour[h] = free[0]
            if free[0] not in self.holds[h]:
                self.holds[h].append(free[0])
            self.stats["detours"][h] += 1
        if self.trigger and push_requests and self._step - self._turn_step >= self.turn_steps:
            r, h = push_requests[0]  # of the pushing robot of the highest priority
            block = set(self.holds[r]) | set(wants[r])
            if self._paths[r] is not None:
                for cell, arc in path_cells(self._paths[r], positions[r])[1]:
                    if arc > PUSH_HORIZON:
                        break
                    block |= set(needed(cell))
            for q in range(n):
                if q != h:
                    block |= set(self.holds[q])
            self._push_block[h] = block - set(here[h])
            self._turns[h] = (self._step, "pushed")
            self._turn_step = self._step
            self._push_step[h] = self._step
            self._off_path[h] = False
            self.turn_log.append((self._step, h, None, "pushed"))
            self.stats_push["replans"] += 1
        if self.trigger and self._step - self._turn_step >= self.turn_steps:
            for r in self.order:
                square, step = self._turn_of[r]
                if self.done[r] or self.detour[r] is not None or self._turns[r] is not None:
                    continue
                refused = self.refused[r] is not None and (self.refused[r] != square
                                                           or self._step - step >= RETRY_STEPS)
                if self._off_path[r] or refused:
                    self._turns[r] = (self._step, "detour" if self._off_path[r] else "refused")
                    self._turn_step = self._step
                    self._turn_of[r] = (self.refused[r], self._step)
                    self.turn_log.append((self._step, r, self.refused[r], self._turns[r][1]))
                    self._off_path[r] = False
                    break
        for r in range(n):
            if self.waiting[r] and not self.done[r]:
                self.stats["wait_steps"][r] += 1
            if (self.waiting[r] or self.detour[r] is not None) and not self.done[r]:
                self.delay[r] += 1
        self.frames.append(dict(
            positions=[np.round(positions[r], 3).tolist() for r in range(n)],
            holds=[list(self.holds[r]) for r in range(n)], detour=list(self.detour), waiting=list(self.waiting),
            pushes=[(r, h) for r, h, _ in pushes], done=list(self.done), order=list(self.order)))

    def _reference(self, r: int, pos: np.ndarray, path: Optional[np.ndarray]):
        if self.detour[r] is not None:
            target = center(self.detour[r])
            num = max(int(np.linalg.norm(target - pos) / 0.1), 1) + 1
            return np.linspace(pos, target, num)[np.newaxis]
        if path is None:
            return None
        route, cells = path_cells(path, pos)
        blocked = next((arc for cell, arc in cells if any(s not in self.holds[r] for s in needed(cell))), None)
        if blocked is None:
            return None
        arc = np.concatenate(([0.0], np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))))
        last = int(np.searchsorted(arc, blocked - HOLD_MARGIN, side="right")) - 1
        if last < 1:  # already at the margin: stay
            return np.stack((pos, pos))[np.newaxis]
        return route[np.newaxis, : last + 1]


def apply_cells(dwa, env, coordinator: CellCoordinator, robot_id: int, num_robots: int) -> None:
    """
    DWA follows the reference path the coordinator allows
    """
    compute = dwa.compute_velocity_command

    def compute_velocity_command(robot_obs, goal_state, reference_path):
        pos = np.asarray(robot_obs.state.pos, dtype=float)
        ids = [i for i in range(num_robots) if i != robot_id]
        others = {i: np.asarray(o.pos, dtype=float) for i, o in zip(ids, env._simulator._other_robots)}
        path = None if reference_path is None else reference_path[0]
        allowed = coordinator.update(robot_id, pos, others, path, np.asarray(goal_state.pos, dtype=float))
        return compute(robot_obs, goal_state, reference_path if allowed is None else allowed)

    dwa.compute_velocity_command = compute_velocity_command


# --- the congestion delay D of a path, for the bid and the planner (merit_token.BID = "cells")
import os  # noqa: E402

# [s] expected wait for a square another robot holds (--tau of experiments/token_replan.py, the runs are in a subprocess)
TAU = float(os.environ.get("MA_REPLAN_TAU", 4.0))
D_HORIZON = 12.0  # [m] squares further ahead along the path are not counted, they will have changed by then
PARKED_DELAY = 100.0  # [s] D of a square a robot at its goal stands in: it does not leave, however far ahead


def parked_squares(coordinator: CellCoordinator, robot_id: int) -> List[Cell]:
    return sorted({c for r in range(coordinator.num_robots) if r != robot_id and coordinator.done[r]
                   for c in coordinator.holds[r]})


def held_by_others(coordinator: CellCoordinator, robot_id: int) -> List[Cell]:
    return [c for r in range(coordinator.num_robots) if r != robot_id and not coordinator.done[r]
            for c in coordinator.holds[r]]


def taken_by_others(coordinator: CellCoordinator, robot_id: int) -> List[Cell]:
    """
    The squares the other robots hold and, with claims, the squares their routes need within CLAIM_DIST (they will
    hold them soon). Not the squares the robot holds itself
    """
    taken = set(held_by_others(coordinator, robot_id))
    if coordinator.claims:
        for q in range(coordinator.num_robots):
            if q == robot_id or coordinator.done[q] or coordinator.detour[q] is not None:
                continue
            if coordinator._paths[q] is None or coordinator.positions[q] is None:
                continue
            for cell, arc in path_cells(coordinator._paths[q], coordinator.positions[q])[1]:
                if arc > CLAIM_DIST:
                    break
                taken |= set(needed(cell))
        taken -= set(coordinator.holds[robot_id])
    return sorted(taken)


def congestion_delay(coordinator: CellCoordinator, robot_id: int, path: np.ndarray, pos: np.ndarray) -> float:
    """
    D [s]: TAU for every square the path needs within D_HORIZON that another robot holds now (taken_by_others)
    """
    taken = set(taken_by_others(coordinator, robot_id))
    _, cells = path_cells(path, pos)
    squares = []
    for cell, arc in cells:
        if arc > D_HORIZON:
            break
        squares += [c for c in needed(cell) if c not in squares]
    delay = TAU * sum(1 for c in squares if c in taken)
    parked = set(parked_squares(coordinator, robot_id))
    if parked and any(c in parked for cell, _ in cells for c in needed(cell)):
        delay += PARKED_DELAY
    return delay


class CellAwarePlanner:
    """
    The global planner with a second candidate: the path that keeps out of the squares the other robots hold.
    The one with the smaller time, length / speed + D, is returned (wait for the squares, or go around them)
    """

    def __init__(self, planner, coordinator: CellCoordinator, robot_id: int, speed: float) -> None:
        self._planner = planner
        self._coordinator = coordinator
        self._robot_id = robot_id
        self._speed = speed
        self._base = None
        self.forced_block: Optional[set] = None  # set for the plan of a "pushed" turn (CellCoordinator.push_block)
        self.stats = dict(plans=0, around=0)

    def __getattr__(self, name):
        return getattr(self._planner, name)

    def set_costmap(self, cost_map) -> None:
        self._base = cost_map
        self._planner.set_costmap(cost_map)

    def get_costmap(self):
        return self._planner.get_costmap()

    def time_of(self, path: np.ndarray) -> float:
        length = float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()) if len(path) > 1 else 0.0
        return length / self._speed + congestion_delay(self._coordinator, self._robot_id, path, path[0])

    def make_plan(self, start_pos: np.ndarray, goal_pos: np.ndarray):
        from navigation_stack_py.utils import MapHandler

        def plan_around(squares):
            occupancy = self._base.get_map_as_np("occupancy").copy()
            res = self._base.get_resolution()
            for i, j in set(squares):
                occupancy[int(X_EDGES[i] / res): int(np.ceil(X_EDGES[i + 1] / res)),
                          int(Y_EDGES[j] / res): int(np.ceil(Y_EDGES[j + 1] / res))] = 1.0
            blocked_map = MapHandler()
            blocked_map.load_map_from_occupancy_map(occupancy, self._base.get_origin(), res)
            self._planner.set_costmap(blocked_map)
            plan = self._planner.make_plan(start_pos, goal_pos)
            self._planner.set_costmap(self._base)
            return plan if reaches(plan) else None

        def reaches(plan) -> bool:
            """
            False for a path that stops before the goal: the planner returns the path up to where the squares (or
            a robot in the scan) cut the goal off, and a robot that follows it stops there
            """
            if plan[1] is None or len(plan[0]) <= 1:
                return False
            return bool(np.linalg.norm(np.asarray(plan[1][0][-1]) - np.asarray(goal_pos)[:2]) <= 1.0)

        own = set(needed(band_cell(start_pos))) | set(needed(band_cell(goal_pos)))
        parked = set(parked_squares(self._coordinator, self._robot_id)) - own if self._base is not None else set()

        if self.forced_block is not None and self._base is not None:
            block, self.forced_block = self.forced_block, None
            forced = plan_around((block | parked) - set(needed(band_cell(start_pos)))) if block else None
            if forced is not None:
                return forced
            self._coordinator.push_failed(self._robot_id)
        direct = plan_around(parked) if parked else None  # never through the square of a robot at its goal
        if direct is None:
            direct = self._planner.make_plan(start_pos, goal_pos)
            if direct[1] is not None and len(direct[0]) > 1 and not reaches(direct):
                self.stats["cut"] = self.stats.get("cut", 0) + 1
                direct = (direct[0], None)  # no path: the env keeps the path it has
        taken = [c for c in taken_by_others(self._coordinator, self._robot_id)
                 if c not in needed(band_cell(start_pos))]
        if self._base is None or not taken or direct[1] is None or len(direct[0]) <= 1:
            return direct
        self.stats["plans"] += 1
        around = plan_around(set(taken) | parked)
        if around is None:
            return direct
        if around[1] is None or len(around[0]) <= 1:
            return direct
        if self.time_of(around[1][0]) < self.time_of(direct[1][0]):
            self.stats["around"] += 1
            return around
        return direct
