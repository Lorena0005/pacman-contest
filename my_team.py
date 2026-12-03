# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html

from collections import deque
import heapq
import os
import random

from contest.capture_agents import CaptureAgent
from contest.game import Directions
from contest.util import nearest_point


def create_team(first_index, second_index, is_red,
                first='OffensiveReflexAgent',
                second='DefensiveReflexAgent',
                num_training=0):
    """Make the two agents for our team."""
    agent_types = {
        'OffensiveReflexAgent': OffensiveReflexAgent,
        'DefensiveReflexAgent': DefensiveReflexAgent,
    }
    if first not in agent_types or second not in agent_types:
        raise ValueError('Unknown agent type in team options')
    return [agent_types[first](first_index), agent_types[second](second_index)]


class ReflexCaptureAgent(CaptureAgent):
    """Common tools used by both agents."""

    def __init__(self, index, time_for_computing=0.1):
        super().__init__(index, time_for_computing)
        self.start = None
        self.home_entries = []
        self.enemy_crossings = []
        self.walkable_neighbors = {}
        self.connected_components = {}

    def register_initial_state(self, game_state):
        self.start = game_state.get_agent_position(self.index)
        super().register_initial_state(game_state)
        walls = game_state.get_walls()
        self.walkable_neighbors = {}
        self.connected_components = {}
        for x in range(walls.width):
            for y in range(walls.height):
                if walls[x][y]:
                    continue
                self.walkable_neighbors[(x, y)] = [
                    neighbor
                    for neighbor in (
                        (x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1)
                    )
                    if (0 <= neighbor[0] < walls.width
                        and 0 <= neighbor[1] < walls.height
                        and not walls[neighbor[0]][neighbor[1]])
                ]
        component_id = 0
        for position in self.walkable_neighbors:
            if position in self.connected_components:
                continue
            self.connected_components[position] = component_id
            pending = [position]
            while pending:
                current = pending.pop()
                for neighbor in self.walkable_neighbors[current]:
                    if neighbor not in self.connected_components:
                        self.connected_components[neighbor] = component_id
                        pending.append(neighbor)
            component_id += 1
        # Find the open squares next to the middle of our side.
        self.enemy_crossings = self._find_enemy_crossings(game_state)
        self.home_entries = [home for home, _ in self.enemy_crossings] or [self.start]

    def _find_enemy_crossings(self, game_state):
        walls = game_state.get_walls()
        midline = walls.width // 2
        self.midline = midline
        home_x = midline - 1 if self.red else midline
        enemy_x = midline if self.red else midline - 1
        return [
            ((home_x, y), (enemy_x, y))
            for y in range(walls.height)
            if not walls[home_x][y] and not walls[enemy_x][y]
        ]

    def _weighted_distances(self, targets, active_ghosts, carrying=0, home_only=False):
        distances = {
            target: cost for target, cost in targets.items()
            if target in self.walkable_neighbors
        }
        pending = [(cost, target) for target, cost in distances.items()]
        heapq.heapify(pending)

        def hazard_cost(position):
            if not active_ghosts or ((position[0] < self.midline) == self.red):
                return 0.0
            distance = min(
                self.get_maze_distance(position, ghost) for ghost in active_ghosts
            )
            if distance == 0:
                return 100.0
            if distance == 1:
                return 20.0 + 4.0 * carrying
            if distance == 2:
                return 6.0 + 2.0 * carrying
            if distance == 3:
                return 1.0 + 0.5 * carrying
            return 0.0

        while pending:
            distance, position = heapq.heappop(pending)
            if distance != distances[position]:
                continue
            step_cost = 1.0 + hazard_cost(position)
            for neighbor in self.walkable_neighbors[position]:
                if home_only and ((neighbor[0] < self.midline) != self.red):
                    continue
                candidate = distance + step_cost
                if candidate < distances.get(neighbor, float('inf')):
                    distances[neighbor] = candidate
                    heapq.heappush(pending, (candidate, neighbor))

        return distances

    def get_successor(self, game_state, action):
        successor = game_state.generate_successor(self.index, action)
        position = successor.get_agent_state(self.index).get_position()
        if position != nearest_point(position):
            # Finish the move so the agent is on a full grid square.
            successor = successor.generate_successor(self.index, action)
        return successor

    def _closest_distance(self, position, targets):
        targets = self._reachable_targets(position, targets)
        if not targets:
            # There is no target to measure.
            return float('inf')
        return min(self.get_maze_distance(position, target) for target in targets)

    def _reachable_targets(self, position, targets):
        if position is None:
            return []
        component = self.connected_components.get(nearest_point(position))
        return [
            target for target in targets
            if self.connected_components.get(nearest_point(target)) == component
        ]

    def _nearest_target(self, position, targets):
        targets = self._reachable_targets(position, targets)
        if not targets:
            return None
        return min(targets, key=lambda target: self.get_maze_distance(position, target))

    @staticmethod
    def _movement_penalty(game_state, agent_index, action):
        penalty = 0.0
        # Prefer moving forward instead of stopping or turning back.
        if action == Directions.STOP:
            penalty += 2.0
        direction = game_state.get_agent_state(agent_index).configuration.direction
        if action == Directions.REVERSE[direction]:
            penalty += 1.0
        return penalty

    @staticmethod
    def _choose_best_action(actions, values):
        best_value = max(values)
        best_actions = [
            action for action, value in zip(actions, values)
            if value == best_value
        ]
        return random.choice(best_actions)

    def _home_distance(self, position):
        return self._closest_distance(position, self.home_entries)

    def choose_action(self, game_state):
        raise NotImplementedError


class OffensiveReflexAgent(ReflexCaptureAgent):
    """Get enemy food and return home before a ghost can catch us."""

    def register_initial_state(self, game_state):
        super().register_initial_state(game_state)
        self.recent_positions = deque(maxlen=6)
        self.escape_target = None
        self.escape_turns = 0
        self.banking = False
        self.debug_stalls = os.getenv("PACMAN_DEBUG_STALLS") == "1"

    def _update_escape_target(self, position, carrying, food, ghosts):
        self.recent_positions.append(position)
        if position == self.escape_target or self.escape_turns == 0:
            self.escape_target = None
        if self.escape_target is not None:
            self.escape_turns -= 1
            return False

        recent = list(self.recent_positions)
        stopped = len(recent) >= 3 and len(set(recent[-3:])) == 1
        oscillating = len(recent) == 6 and len(set(recent)) == 2
        if not (stopped or oscillating):
            return False

        crossing_fields = [home if carrying else away
                           for home, away in self.enemy_crossings]
        candidates = crossing_fields if carrying else crossing_fields + food
        targets = self._reachable_targets(position, candidates)
        visited = set(recent)
        alternatives = [target for target in targets if target not in visited]
        if alternatives:
            def target_cost(target):
                distance = self.get_maze_distance(position, target)
                danger = self._closest_distance(target, ghosts)
                return distance + 8.0 * max(0, 5 - danger)

            self.escape_target = min(alternatives, key=target_cost)
            self.escape_turns = 12
            self.recent_positions.clear()
        return True

    def choose_action(self, game_state):
        actions = game_state.get_legal_actions(self.index)
        if not actions:
            return Directions.STOP

        current_state = game_state.get_agent_state(self.index)
        current_position = current_state.get_position()
        food = self.get_food(game_state).as_list()
        capsules = self.get_capsules(game_state)
        opponents = [
            game_state.get_agent_state(index)
            for index in self.get_opponents(game_state)
        ]
        active_ghosts = [
            opponent.get_position()
            for opponent in opponents
            if (opponent.get_position() is not None
                and not opponent.is_pacman
                and opponent.scared_timer == 0)
        ]
        nearest_ghost = self._closest_distance(current_position, active_ghosts)
        carrying = current_state.num_carrying
        stalled = self._update_escape_target(
            current_position, carrying, food, active_ghosts
        )
        team_sign = 1 if self.red else -1
        home_distance = self._home_distance(current_position)
        ghost_timers = [
            opponent.scared_timer for opponent in opponents
            if not opponent.is_pacman
        ]
        safe_turns = min(ghost_timers, default=0)

        if not current_state.is_pacman or carrying == 0:
            self.banking = False
        elif (nearest_ghost <= 5 or home_distance <= 2 or len(food) <= 2
              or carrying >= (7 if safe_turns > home_distance + 5 else 3)):
            # Commit until deposited, even if a pursuing ghost leaves sight.
            self.banking = True

        targets = {}
        if self.escape_target is not None:
            targets[self.escape_target] = 0.0
        elif self.banking:
            targets = dict.fromkeys(self.home_entries, 0.0)
        elif current_state.is_pacman:
            for pellet in food:
                danger = self._closest_distance(pellet, active_ghosts)
                targets[pellet] = (
                    0.35 * self._home_distance(pellet)
                    + 5.0 * max(0, 4 - danger)
                )
            if nearest_ghost <= 7:
                for capsule in capsules:
                    targets[capsule] = 0.0
            if not targets:
                targets = dict.fromkeys(self.home_entries, 0.0)
        else:
            for home, away in self.enemy_crossings:
                danger = self._closest_distance(away, active_ghosts)
                targets[home] = (
                    0.5 * self._closest_distance(away, food)
                    + 6.0 * max(0, 5 - danger)
                )

        finite_targets = {point: cost for point, cost in targets.items()
                          if cost < float('inf')}
        distances = self._weighted_distances(
            finite_targets, active_ghosts if current_state.is_pacman else [],
            carrying, home_only=not current_state.is_pacman and self.escape_target is None
        )
        crossing_sources = {away: home for home, away in self.enemy_crossings}

        values = []
        for action in actions:
            successor = self.get_successor(game_state, action)
            next_state = successor.get_agent_state(self.index)
            next_position = next_state.get_position()
            score_gain = team_sign * (successor.get_score() - game_state.get_score())
            respawned = (
                current_state.is_pacman
                and not next_state.is_pacman
                and next_position == self.start
                and score_gain <= 0
                and (carrying > 0 or self.start not in self.home_entries)
            )
            if respawned:
                values.append(-float("inf"))
                continue

            if score_gain > 0:
                values.append(40.0 * score_gain - self._movement_penalty(game_state, self.index, action))
                continue

            route_position = next_position
            entry_step = not current_state.is_pacman and next_state.is_pacman
            if entry_step and self.escape_target is None:
                route_position = crossing_sources.get(next_position, next_position)
            distance = distances.get(route_position, float('inf'))
            value = -3.0 * distance if distance < float('inf') else -2000.0
            if entry_step and self.escape_target is None:
                value += 5.0
            if next_state.num_carrying > carrying:
                value += 5.0
            capsule_eaten = bool(capsules) and len(self.get_capsules(successor)) < len(capsules)
            if capsule_eaten:
                value += 18.0
            if next_state.is_pacman and not capsule_eaten:
                threat = self._closest_distance(next_position, active_ghosts)
                if threat <= 2:
                    value -= (3 - threat) * (12.0 + 4.0 * carrying)
            elif next_state.scared_timer > 0:
                visible_invaders = [
                    opponent.get_position()
                    for opponent in opponents
                    if opponent.is_pacman and opponent.get_position() is not None
                ]
                invader_distance = self._closest_distance(
                    next_position, visible_invaders
                )
                if invader_distance <= 3:
                    value -= (4 - invader_distance) * 8.0

            value -= self._movement_penalty(game_state, self.index, action)
            values.append(value)

        chosen = self._choose_best_action(actions, values)
        if self.debug_stalls and stalled:
            print(
                f"Agent {self.index} stalled at {current_position}, carrying={carrying}, "
                f"returning={self.banking}, ghosts={active_ghosts}, "
                f"escape={self.escape_target}, scores={dict(zip(actions, values))}, "
                f"chosen={chosen}",
                flush=True,
            )
        return chosen


class DefensiveReflexAgent(ReflexCaptureAgent):
    """Chase enemy Pacmen and guard our side."""

    def __init__(self, index, time_for_computing=0.1):
        super().__init__(index, time_for_computing)
        self.intruder_target = None
        self.intruder_target_age = 0

    def choose_action(self, game_state):
        actions = game_state.get_legal_actions(self.index)
        if not actions:
            return Directions.STOP

        agent_state = game_state.get_agent_state(self.index)
        position = agent_state.get_position()
        opponents = [
            game_state.get_agent_state(index)
            for index in self.get_opponents(game_state)
        ]
        invaders = [
            opponent.get_position()
            for opponent in opponents
            if opponent.is_pacman and opponent.get_position() is not None
        ]

        target = None
        chase_invader = bool(invaders) and agent_state.scared_timer == 0
        if agent_state.is_pacman:
            # If we crossed the middle, return to our own side.
            target = self._nearest_target(position, self.home_entries)
        elif chase_invader:
            target = self._nearest_target(position, invaders)
            intruder_position = target
            if target is not None:
                intruder = next(
                    opponent for opponent in opponents
                    if opponent.is_pacman and opponent.get_position() == target
                )
                if intruder.num_carrying > 0:
                    exit_cell = self._nearest_target(target, self.home_entries)
                    if exit_cell is not None and (
                        self.get_maze_distance(position, exit_cell) + 1
                        < self.get_maze_distance(target, exit_cell)
                    ):
                        target = exit_cell
            self.intruder_target = intruder_position
            self.intruder_target_age = 0
        else:
            previous = self.get_previous_observation()
            if previous is not None:
                # Check if food disappeared since our last turn.
                previous_food = set(
                    self.get_food_you_are_defending(previous).as_list()
                )
                current_food = set(
                    self.get_food_you_are_defending(game_state).as_list()
                )
                missing_food = list(previous_food - current_food)
                if missing_food:
                    self.intruder_target = self._nearest_target(
                        position, missing_food
                    )
                    self.intruder_target_age = 0
                elif self.intruder_target is not None:
                    self.intruder_target_age += 1
                    if self.intruder_target_age > 4:
                        self.intruder_target = None

            target = self.intruder_target
            if target is None:
                # No lost food or invader was seen, so guard the middle.
                target = self._nearest_target(position, self.home_entries)

        values = []
        for action in actions:
            successor = self.get_successor(game_state, action)
            next_state = successor.get_agent_state(self.index)
            next_position = next_state.get_position()
            if next_state.is_pacman:
                if not agent_state.is_pacman:
                    values.append(-float("inf"))
                    continue
                value = -3.0 * self._home_distance(next_position)
            elif target is not None:
                distance = self._closest_distance(next_position, [target])
                value = -2.0 * distance
                if chase_invader:
                    # Commit to the chosen intercept or chase target.
                    value -= 5.0 * distance
            else:
                value = 0.0

            if chase_invader and any(
                game_state.get_agent_state(index).is_pacman
                and game_state.get_agent_state(index).get_position() is not None
                and not successor.get_agent_state(index).is_pacman
                for index in self.get_opponents(game_state)
            ):
                value += 50.0

            if invaders and agent_state.scared_timer > 0:
                # Keep away from invaders while we are scared.
                distance = self._closest_distance(next_position, invaders)
                value += min(distance, 8) * 1.5

            value -= self._movement_penalty(game_state, self.index, action)
            values.append(value)

        return self._choose_best_action(actions, values)


