"""External input programming for the simulation."""

from __future__ import annotations

import copy
from typing import Optional

import numpy as np
import jax.numpy as jnp
from jax import grad
from numpy import zeros, ones
from numpy.typing import NDArray

import helpers_builders
from config import ExperimentConfig

from typing import TYPE_CHECKING, Callable, Union, Optional

import helpers_builders, control

if TYPE_CHECKING:
    from StateClass import StateClass
    from EquilibriumClass import EquilibriumClass
    from VariablesClass import VariablesClass


class SupervisorClass:
    """Hold integration times, initial states, and the imposed displacement."""

    def __init__(self, cfg: ExperimentConfig, State: "StateClass", Eq: "EquilibriumClass") -> None:
        # read from CFG
        self.cfg = cfg.Sprvsr
        if cfg.Sprvsr.n_timepoints < 2:
            raise ValueError("n_timepoints must be at least two.")
        if cfg.Sprvsr.duration <= 0:
            raise ValueError("duration must be positive.")
        self.impulse_type = cfg.Sprvsr.impulse_type
        self.amplitude = cfg.Sprvsr.amplitude
        self.frequency = cfg.Sprvsr.frequency
        self.gaussian_width = cfg.Sprvsr.gaussian_width
        self.start_time = cfg.Sprvsr.start_time
        self.second_pulse_factor = cfg.Sprvsr.second_pulse_factor
        self.timepoints = jnp.linspace(0, cfg.Sprvsr.duration, cfg.Sprvsr.n_timepoints)
        self.rtol = cfg.Sprvsr.rtol
        self.atol = cfg.Sprvsr.atol
        self.mxstep = cfg.Sprvsr.mxstep
        self.import_phase_diagrams = cfg.Sprvsr.import_phase_diagrams
        self.phase_diagram_dir = cfg.Sprvsr.phase_diagram_dir

        self.T: int = cfg.Sprvsr.T  # training steps
        self.alpha: float = cfg.Sprvsr.alpha
        self.A_norm: float = copy.copy(self.amplitude)
        self.lo_A: float = cfg.Sprvsr.lo_A
        self.hi_A: float = cfg.Sprvsr.hi_A
        self.algorithm: str = cfg.Sprvsr.algorithm
        self.loss_type: str = cfg.Sprvsr.loss_type
        if self.loss_type == "state":
            self.loss_fn = self.loss_state

        if self.algorithm == "short":
            self.calc_update_vals_fn = self.BEASTAL_short
        elif self.algorithm == "long":
            self.calc_update_vals_fn = self.BEASTAL_long
        elif self.algorithm == "random":
            self.calc_update_vals_fn = self.random
            rng = np.random.default_rng(self.cfg.rand_key_dataset)
            self.random_dataset_series = rng.uniform(-1, 1, size=(self.T,))
        self.n_a, self.n_f = self.cfg.n_A, self.cfg.n_f
        self.As = np.concatenate((np.linspace(-self.cfg.A_max, -self.cfg.A_min, self.n_a//2), np.linspace(self.cfg.A_min, self.cfg.A_max, self.n_a - self.n_a//2)))
        self.fs = np.linspace(self.cfg.f_min, self.cfg.f_max, self.n_f)
        self.study_states = tuple(format(number, f'0{cfg.Variabs.n_units}b') for number in range(2 ** cfg.Variabs.n_units))
        self.n_state = len(self.study_states)
        self.A_in_t = np.zeros(self.T)
        self.f_in_t = np.zeros(self.T)
        
        self.dLoss_do_in_t: NDArray[np.float32] = zeros((self.T, cfg.Variabs.n_units), dtype=np.float32)  # (T,B)
        self.loss_in_t: NDArray[np.float32] = zeros((self.T,), dtype=np.float32)  # (T,)
        self.update_A_in_t: NDArray[np.float32] = zeros((self.T,), dtype=np.float32)  # (T,)
        self.reset_A_in_t: NDArray[np.float32] = np.full((self.T,), np.nan, dtype=np.float32)  # (T,)
        self.positivity_in_t: NDArray[np.float32] = zeros((self.T,), dtype=np.float32)  # (T,)
        # if len(self.desired_state) != cfg.Variabs.n_units or any(bit not in "01" for bit in self.desired_state):
        #     raise ValueError("desired_state must contain one binary entry per physical unit.")
        # self.desired_state: NDArray[np.float32] = np.asarray([int(bit) for bit in self.desired_state], dtype=np.float32)
        if self.loss_type == "state":
            self.measured_state: NDArray[np.float32] | None = None
        elif self.loss_type == "force":
            self.measured_force: NDArray[np.float32] | None = None 
        self.dLoss_do: NDArray[np.float32] = zeros((cfg.Variabs.n_units,), dtype=np.float32)
        self.loss: float = 0.0
        self.update_A_nxt: float = 0.0
        self.reset_A_nxt: float | None = None

        self.impulse_dyn: jnp.ndarray | None = None

        # Store objects whose identities remain but array change
        self.State = State
        self.Eq = Eq

    def set_desired_state(self, desired_state: Optional[None] = None, desired_force: Optional[None] = None):
        """
        Codex please document
        """
        if desired_state is not None:
            desired_state_str = desired_state
        else:
            desired_state_str = self.cfg.desired_state            
        self.desired_state = np.asarray([int(bit) for bit in desired_state_str], dtype=np.float32)
        if self.loss_type == "force":
            self.desired_force = np.asarray(desired_force)

    def program_impulse(self, impulse_type: Optional[str] = None, timepoints: Optional[jnp.ndarray] = None, amplitude: Optional[float] = None,
                        start_time: Optional[float] = None, frequency: Optional[float] = None, width: Optional[float] = None) -> jnp.ndarray:
        """Create and store the configured displacement history."""
        # inherit from self
        impulse_type = self.impulse_type if impulse_type is None else impulse_type
        timepoints = self.timepoints if timepoints is None else timepoints
        amplitude = self.amplitude if amplitude is None else amplitude
        start_time = self.start_time if start_time is None else start_time
        frequency = self.frequency if frequency is None else frequency

        # user specified
        if impulse_type == "single_sine_cycle":
            impulse_dyn = helpers_builders.single_sine_cycle(timepoints, amplitude, start_time, frequency)
        elif impulse_type == "gaussian":
            width = self.gaussian_width if width is None else width
            impulse_dyn = helpers_builders.gaussian_impulse(timepoints, amplitude, start_time, width=width, frequency=frequency)
        elif impulse_type == "two_gaussian":
            width = self.gaussian_width if width is None else width
            if width is None:
                width = 1 / (4 * jnp.sqrt(2 * jnp.log(2)) * frequency)
            impulse_dyn = helpers_builders.twogaussian_impulse(timepoints, amplitude, width, start_time, self.second_pulse_factor)
        else:
            raise ValueError(f"Unknown impulse_type: {impulse_type}")

        # save in self
        self.impulse_dyn = impulse_dyn
        return impulse_dyn

    def measure(self) -> None:
        """Store the current measured state for the configured loss."""
        if self.loss_type == "state":
            self.measured_state = np.asarray(self.State.state, dtype=np.float32)
        elif self.loss_type == "force":
            self.send_impulse()
            self.measured_force = np.asarray(self.Eq.F_dyn, dtype=np.float32)

    def send_impulse(self) -> None:
        """
        Send the impulse, calculate dynamics in Eq class
        """
        self.Eq.solve(self.State, self)

    def calc_loss(self, t: int, measured_state: NDArray[np.number] | None = None) -> float:
        """Store the squared state loss and ``dLoss_do = partial L / partial B`` at step ``t``."""
        if measured_state is not None:
            self.measured_state = np.asarray(measured_state, dtype=np.float32)
        self.dLoss_do = self.loss_fn()
        self.loss = float(np.sum(np.square(self.dLoss_do)))
        self.dLoss_do_in_t[t] = self.dLoss_do
        self.loss_in_t[t] = self.loss
        return self.loss

    def calc_update_vals(self, t: int) -> tuple[float, ...]:
        """Calculate ``A(t)`` and return the pulse amplitudes to apply in order.

        The long algorithm returns ``(-A(t-1), A(t))`` when its reset condition is met; 
        otherwise both algorithms return only ``(A(t),)``.
        """
        dLoss_prev = ones(self.dLoss_do.shape, dtype=np.float32) if t == 0 else self.dLoss_do_in_t[t-1]
        A_prev = self.lo_A if t == 0 else float(self.update_A_in_t[t-1])
        self.reset_A_nxt, self.update_A_nxt = self.calc_update_vals_fn(t, self.dLoss_do, dLoss_prev, A_prev)
        # cap A if exceeding thresh
        if self.update_A_nxt > self.hi_A:
            self.update_A_nxt = self.hi_A
        self.update_A_in_t[t] = self.update_A_nxt
        self.reset_A_in_t[t] = np.nan if self.reset_A_nxt is None else self.reset_A_nxt
        return (self.update_A_nxt,) if self.reset_A_nxt is None else (self.reset_A_nxt, self.update_A_nxt)

    def BEASTAL_short(self, t, dLoss_do, dLoss_prev, A_prev):
        """
        Codex please document
        """
        dLoss_last_prev = self._last_nonzero(dLoss_prev)
        dLoss_last_curr = self._last_nonzero(dLoss_do)
        abs_A_prev = np.abs(A_prev)
        update_A_nxt = dLoss_last_curr * (dLoss_last_prev * A_prev + self.alpha * self.A_norm)  # Best Sep11?
        # update_A_nxt = (dLoss_last_curr + dLoss_last_prev)/2 * A_prev + self.alpha * self.A_norm * dLoss_last_prev  # new attempt Sep23
        # update_A_nxt = dLoss_last_curr * (dLoss_last_prev * A_prev + self.alpha * self.A_norm * dLoss_last_curr)  # shitty Sep23
        return None, update_A_nxt

    def BEASTAL_long(self, t, dLoss_do, dLoss_prev, A_prev):
        """
        Codex please document
        """
        dLoss_last_prev = self._last_nonzero(dLoss_prev)
        dLoss_last_curr = self._last_nonzero(dLoss_do)
        update_A_nxt = dLoss_last_curr * (dLoss_last_prev * A_prev + self.alpha * self.A_norm)
        reset_A_nxt = None
        if t > 0:
            last_curr_index = self._last_nonzero_index(self.dLoss_do)
            if last_curr_index is not None and np.any(np.asarray(self.dLoss_do[:last_curr_index]) * \
                                                      np.asarray(dLoss_prev[:last_curr_index]) != 0):
                reset_A_nxt = -A_prev
        return reset_A_nxt, update_A_nxt

    def random(self, t, dLoss_do, dLoss_prev, A_prev):
        """
        Codex please document
        """
        lo = self.lo_A
        hi = self.hi_A
        rnd_num = self.random_dataset_series[t]
        update_A_nxt = np.sign(rnd_num) * ((hi-lo) * np.abs(rnd_num) + lo)
        reset_A_nxt = None
        return reset_A_nxt, update_A_nxt

    def amplitude_study(self) -> dict[str, NDArray[np.int64]]:
        """Inputs: self.As [m], self.fs [Hz], study_states, and configured dynamics.
        Outputs: store and return {initial_state: (n_a, n_f) final-state grid}, using separate dynamics.
        """
        study_supervisor, study_state, study_eq = copy.copy(self), copy.copy(self.State), copy.copy(self.Eq)
        study_supervisor.State, study_supervisor.Eq = study_state, study_eq
        self.parameter_states_by_state, self.state_number_grids_by_state = {}, {}
        for initial_state in self.study_states:
            parameter_states = []
            for amplitude in self.As:
                for frequency in self.fs:
                    study_state.set_state(study_eq.Variabs, initial_state)
                    study_supervisor.program_impulse(impulse_type=self.cfg.study_impulse_type, amplitude=float(amplitude), frequency=float(frequency))
                    study_eq.solve(study_state, study_supervisor)
                    if not np.all(np.isfinite(study_state.delta)):
                        raise RuntimeError(f'Nonfinite final displacement at A={amplitude:g} m, f={frequency:g} Hz.')
                    parameter_states.append((float(amplitude), float(frequency), study_state.state.copy()))
            self.parameter_states_by_state[initial_state] = parameter_states
            self.state_number_grids_by_state[initial_state] = np.array([helpers_builders.state_to_number(row[2]) for row in parameter_states]).reshape(self.n_a, self.n_f)
            print(f'Initial {initial_state}: completed {len(parameter_states)} amplitude simulations')
        return self.state_number_grids_by_state

    def calc_optimal_policy_given_P(self, P: NDArray[np.float64], desired_state: str | None = None) -> NDArray[np.float64]:
        """Inputs: P shaped (n_state, n_state, n_f, n_a), binary desired_state (default: config), and policy settings.
        Outputs: store optimal_mu indices (f, A); store and return (n_state, 2) optimal_policy rows (A [m], f [Hz]).
        """
        self.set_desired_state(desired_state)
        desired_state = helpers_builders.state_to_number(self.desired_state)
        mu = np.tile(self.cfg.policy_mu0, (self.n_state, 1))
        self.c = control.calc_c(desired_state, self.n_state)
        for _ in range(self.cfg.policy_iters):
            self.P_mu = control.calc_P_mu(P, mu, desired_state)
            self.x = control.calc_x(self.P_mu, self.c, desired_state)
            self.H = np.moveaxis(P, 1, -1) @ self.x
            min_indices = self.H.reshape(self.n_state, -1).argmin(axis=1)
            mu_new = np.column_stack(np.unravel_index(min_indices, (self.n_f, self.n_a)))
            # Keep current actions on ties and at the absorbing target.
            ties = self.H[np.arange(self.n_state), mu[:, 0], mu[:, 1]] == self.H[np.arange(self.n_state), mu_new[:, 0], mu_new[:, 1]]
            mu_new[ties] = mu[ties]
            mu_new[desired_state] = mu[desired_state]
            if np.array_equal(mu_new, mu):
                break
            mu = mu_new
        else:
            raise RuntimeError("Optimal policy did not converge within policy_iters.")
        self.optimal_mu = mu
        self.optimal_policy = np.column_stack((self.As[mu[:, 1]], self.fs[mu[:, 0]]))
        return self.optimal_policy

    def calc_A_f_given_state(self, t: int) -> None:
        """Inputs: history index t, self.State.state bits, and self.optimal_policy.
        Outputs: None; store amplitude [m], frequency [Hz], and their history entries at t.
        """
        state = helpers_builders.state_to_number(self.State.state)
        self.amplitude = self.optimal_policy[state, 0]
        self.frequency = self.optimal_policy[state, 1]

        self.A_in_t[t] = self.amplitude
        self.f_in_t[t] = self.frequency

    @staticmethod
    def _last_nonzero(dLoss: NDArray[np.number]) -> float:
        """Return the final nonzero entry, or zero when all entries are zero."""
        nonzero_indices = np.flatnonzero(dLoss)
        return float(dLoss[nonzero_indices[-1]]) if nonzero_indices.size else 0.0

    @staticmethod
    def _last_nonzero_index(dLoss: NDArray[np.number]) -> int | None:
        """Return the index of the final nonzero entry, or ``None`` when all entries are zero."""
        nonzero_indices = np.flatnonzero(dLoss)
        return int(nonzero_indices[-1]) if nonzero_indices.size else None

    # ------------
    # Impulse
    # -----------
    def impulse_fn(self, time: jnp.ndarray) -> jnp.ndarray:
        """Interpolate the programmed displacement at ``time``."""
        if self.impulse_dyn is None:
            raise RuntimeError("Call program_impulse() before evaluating the impulse.")
        return jnp.interp(time, self.timepoints, self.impulse_dyn)

    def dimpulse_fn(self, time: float) -> jnp.ndarray:
        """Return the derivative of the interpolated displacement."""
        return grad(self.impulse_fn)(time)

    # ------------
    # Loss functions
    # -----------
    def loss_state(self) -> NDArray[np.float32]:
        """Return the signed bit error ``desired_state - measured_state``."""
        if self.measured_state is None:
            raise RuntimeError("Set measured_state or pass it to calc_loss() before calculating the loss.")
        if self.measured_state.shape != self.desired_state.shape:
            raise ValueError("measured_state must contain one binary entry per physical unit.")
        return np.asarray(self.desired_state - self.measured_state, dtype=np.float32)
