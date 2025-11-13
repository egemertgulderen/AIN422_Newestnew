# src/data_gen/pymunk_env.py

import math
import random
from typing import Optional

import numpy as np
import pymunk


class BouncingBallsEnv:
    """
    Pymunk-based environment for the simple constant-mass bouncing balls world
    used in the NPE paper (Section 3.1, Prediction).

    World:
        - 800 x 600 pixels
        - Axis-aligned rigid walls
        - No gravity, no friction

    Objects:
        - Balls with equal mass and radius
        - Initial positions: random, non-overlapping
        - Initial velocities: random direction, speed <= max_speed

    Physics stepping:
        - Each *data timestep* consists of `steps_per_frame` small Pymunk steps,
          each with dt = 1.0 / steps_per_frame.
        - This reduces tunneling and interpenetrations.

    Normalization:
        - position_normalize_constant (PNC) = 800.0
        - velocity_normalize_constant (VNC) = 60.0
        - state per object: [px/PNC, py/PNC, vx/VNC, vy/VNC, m_norm]
          with m_norm = 1.0 (constant mass world).
    """

    def __init__(
        self,
        width: int = 800,
        height: int = 600,
        ball_radius: float = 60.0,
        ball_mass: float = 1.0,
        max_speed: float = 60.0,
        steps_per_frame: int = 5,
        position_normalize: float = 800.0,
        velocity_normalize: float = 60.0,
        solver_iterations: int = 30,
    ):
        self.width = int(width)
        self.height = int(height)
        self.ball_radius = float(ball_radius)
        self.ball_mass = float(ball_mass)
        self.max_speed = float(max_speed)

        # Physics stepping: many small steps per data frame
        self.steps_per_frame = int(steps_per_frame)
        assert self.steps_per_frame >= 1
        self.dt = 1.0 / float(self.steps_per_frame)

        self.position_normalize = float(position_normalize)
        self.velocity_normalize = float(velocity_normalize)

        self.solver_iterations = int(solver_iterations)

        # State dimension: [px_norm, py_norm, vx_norm, vy_norm, m_norm]
        self.state_dim = 5

        self.space: Optional[pymunk.Space] = None
        self.bodies = []  # list of dynamic bodies

        self._build_space()

    # ------------------------------------------------------------------
    # Internal setup
    # ------------------------------------------------------------------
    def _build_space(self):
        """Create a fresh pymunk Space with static walls and tuned iterations."""
        self.space = pymunk.Space()
        self.space.gravity = (0.0, 0.0)
        self.space.iterations = self.solver_iterations

        static_body = self.space.static_body
        walls = [
            # Bottom
            pymunk.Segment(static_body, (0, 0), (self.width, 0), 0.0),
            # Top
            pymunk.Segment(static_body, (0, self.height), (self.width, self.height), 0.0),
            # Left
            pymunk.Segment(static_body, (0, 0), (0, self.height), 0.0),
            # Right
            pymunk.Segment(static_body, (self.width, 0), (self.width, self.height), 0.0),
        ]

        for w in walls:
            w.elasticity = 1.0
            w.friction = 0.0

        self.space.add(*walls)
        self.bodies = []

    def _random_non_overlapping_position(self, rng: random.Random) -> tuple[float, float]:
        """Sample a random position that is not overlapping existing balls."""
        max_tries = 1000
        r = self.ball_radius

        for _ in range(max_tries):
            x = rng.uniform(r, self.width - r)
            y = rng.uniform(r, self.height - r)

            ok = True
            for body in self.bodies:
                bx, by = body.position
                # Require centers to be at least 2*r apart (no overlap)
                if math.hypot(x - bx, y - by) < 2.0 * r:
                    ok = False
                    break

            if ok:
                return x, y

        raise RuntimeError("Could not find non-overlapping initial position for ball.")

    def _random_velocity(self, rng: random.Random) -> tuple[float, float]:
        """
        Sample a random velocity with magnitude up to self.max_speed.

        Angle ~ Uniform[0, 2π), speed ~ Uniform[0, max_speed].
        Velocity is in pixels per *data timestep*; since we do
        steps_per_frame small physics steps, displacement per physics
        step is scaled by dt internally.
        """
        angle = rng.uniform(0.0, 2.0 * math.pi)
        speed = rng.uniform(0.0, self.max_speed)
        vx = speed * math.cos(angle)
        vy = speed * math.sin(angle)
        return vx, vy

    def _clamp_speeds(self):
        """Clamp velocities of all bodies to [-max_speed, max_speed] in magnitude."""
        for body in self.bodies:
            vx, vy = body.velocity
            speed = math.hypot(vx, vy)
            if speed > self.max_speed and speed > 0.0:
                scale = self.max_speed / speed
                body.velocity = (vx * scale, vy * scale)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def reset(self, num_objects: int, rng: Optional[random.Random] = None):
        """
        Reset the environment with a new set of balls.

        Args:
            num_objects: number of balls to spawn.
            rng: optional random.Random instance for determinism.
        """
        if rng is None:
            rng = random.Random()

        self._build_space()
        self.num_objects = int(num_objects)
        self.bodies = []

        for _ in range(self.num_objects):
            x, y = self._random_non_overlapping_position(rng)
            vx, vy = self._random_velocity(rng)

            moment = pymunk.moment_for_circle(self.ball_mass, 0.0, self.ball_radius)
            body = pymunk.Body(self.ball_mass, moment)
            body.position = (x, y)
            body.velocity = (vx, vy)

            shape = pymunk.Circle(body, self.ball_radius)
            shape.elasticity = 1.0
            shape.friction = 0.0

            self.space.add(body, shape)
            self.bodies.append(body)

        # Enforce max speed at start just in case
        self._clamp_speeds()

    def step(self, substeps: Optional[int] = None):
        """
        Advance the simulation by `substeps` physics steps.

        If substeps is None, use self.steps_per_frame, so that
        one call to step() corresponds to a single data timestep.
        """
        if substeps is None:
            substeps = self.steps_per_frame

        for _ in range(substeps):
            self.space.step(self.dt)
            self._clamp_speeds()

    def get_state(self) -> np.ndarray:
        """
        Get the current normalized state for all balls.

        Returns:
            state: np.ndarray of shape (num_objects, 5)
                [px_norm, py_norm, vx_norm, vy_norm, m_norm]
        """
        state = np.zeros((self.num_objects, self.state_dim), dtype=np.float32)

        for i, body in enumerate(self.bodies):
            x, y = body.position
            vx, vy = body.velocity

            # Clamp velocities before normalizing to enforce [-max_speed, max_speed]
            vx = float(max(-self.max_speed, min(self.max_speed, vx)))
            vy = float(max(-self.max_speed, min(self.max_speed, vy)))

            px_norm = x / self.position_normalize
            py_norm = y / self.position_normalize
            vx_norm = vx / self.velocity_normalize
            vy_norm = vy / self.velocity_normalize
            m_norm = 1.0  # constant mass world

            state[i, 0] = px_norm
            state[i, 1] = py_norm
            state[i, 2] = vx_norm
            state[i, 3] = vy_norm
            state[i, 4] = m_norm

        return state

    def rollout(
        self,
        num_trajectories: int,
        num_steps: int,
        num_objects: int,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generate multiple trajectories from random initial conditions.

        Args:
            num_trajectories: number of independent rollouts
            num_steps: number of *data* timesteps per trajectory
            num_objects: number of balls in each trajectory
            seed: optional seed for reproducibility

        Returns:
            trajectories: np.ndarray of shape
                (num_trajectories, num_steps, num_objects, 5)
        """
        if seed is None:
            rng = random.Random()
        else:
            rng = random.Random(seed)

        trajectories = np.zeros(
            (num_trajectories, num_steps, num_objects, self.state_dim),
            dtype=np.float32,
        )

        for traj_idx in range(num_trajectories):
            # For determinism across trajectories
            if seed is None:
                local_rng = rng
            else:
                local_rng = random.Random(seed + traj_idx)

            self.reset(num_objects=num_objects, rng=local_rng)

            for t in range(num_steps):
                trajectories[traj_idx, t] = self.get_state()
                # One *data* step: many small physics steps
                self.step()

        return trajectories
