"""User-editable configuration for the bistable mass-in-mass simulation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import jax.numpy as jnp


@dataclass(frozen=True)
class VariablesConfig:
    """Physical and geometric parameters."""

    n_units: int = 3  # number of Von Mises trusses
    driven_node: str = "1st"  # impulse given to right "1st" or left "last" sides
    truss_model: str = "Trusses"  # "Trusses" (account for tangent angle) or "4th Order" (polynomial approximation with 2 wells)
    # truss_model: str = "4th Order"  # "Trusses" or "4th Order"
    setup = 'experiment_1st_mass'  # repeat Audrey's first truss n_units times
                                     # Options: 'experiment_full', 'experiment_1st_mass', 'experiment_single', 'increasing_b', 'increasing_theta0', or 'increasing_m'
    # setup = 'experiment_full'

    # parameters for 4th order polynomial, currently not in use
    k2: float = 125.0
    k4: float = 309828.0

    # actual truss parameters
    experimental_data_dir: Path = Path("Audrey_exp_data")
    reference_length: float = 86e-3  # [mm] for pixel to mm conversion
    increasing_b_mm: tuple[float, ...] = (8.3, 8.7, 9.3)  # b parameters for each truss increasing
    increasing_theta0_rise_mm: tuple[float, ...] = (8.3, 10.7, 12.3)  # rest angle for each truss increasing
    increasing_theta0_span_mm: float = 40.0

    # contact
    # k_c: float = 5e3  # contact stiffness [N/m] (=[kg/s^2])
    k_c: float = 0  # no contact stiffness [N/m]
    eps: float = 0.4e-3  # clearance beyond the second equilibrium before contact [m]

    # relevant for both
    k_truss: float = 1428.0  # stiffness of one Von Mises truss arm, [N/m] (=[kg/s^2]), 1st paper
    m1 = 70*10**(-3) # m_out [kg], 1st paper
    # m1: float = 33.6e-3  # outer, 2nd paper beginning
    # m1: float = 30e-3  # outer, discerning mass Oct1
    # m2 = 30e-3 # uniform physical inner masses [kg], 1st paper
    m2 = 35e-3 # param study
    # m2: float = 3.8e-3  # inner, 2nd paper beginning
    increasing_m_range: tuple[float, float] = (3.8, 8.5)
    # k1 = 125 # [N/m]  # outer, 1st paper
    # k1: float = 2 * 1020.0  # outer, 2nd paper [N/m] (=[kg/s^2])
    # k1 = 500  # [N/m] discerning force Oct1
    k1 = 125 # [N/m]  # parameter study
    c1: float = 0.22  # damping of outer mass [kg/s], 1st paper
    c2: float = 0.1  # damping of inner mass [kg/s], 1st paper
    mu_k: float = 0.0675  # coefficient of kinetic friction
    beta: float = 100.0   # smoothing factor for friction force [s/m]


@dataclass(frozen=True)
class SupervisorConfig:
    """Initial-state, input-pulse, and integration parameters."""

    initial_states: tuple[str, ...] = ("000", "001", "010", "011", "100", "101", "110", "111")
    # initial_states: tuple[str, ...] = ("0000", "0001")
    desired_state: str = "110"
    # desired_state: str = "1011"
    impulse_type: str = "single_sine_cycle"  # Options: 'single_sine_cycle' or 'gaussian'
    # amplitude = 22*10**(-3) # Peak amplitude [m], 1st paper to buckle
    amplitude: float = 1.8e-3  # probe 2nd paper
    # amplitude: float = 2.5e-3  # my try Sep29
    # frequency: float = 10  # probe 1st paper
    # frequency: float = 23.3  # probe 2nd paper
    frequency: float = 23.3  # discerning force Oct1
    gaussian_width: float | None = None
    start_time: float = 0.025  # Start-time offset [s] for both input types
    second_pulse_factor: float = 1.5
    n_timepoints: int = 1000  # for equilibrium integration
    # f_cutoff: int = 100  # [Hz]
    # duration: float = n_timepoints / (4*f_cutoff)
    duration = 0.75
    import_phase_diagrams: bool = True  # if False, will calculate phase diagrams from scratch
    phase_diagram_dir: Path = Path("../data/Dec14")
    phase_diagram_filename: str = "phase_diagrams.csv"  # exact file to import or create

    # for ODE solution, not in use, should I omit those?
    rtol: float = 1e-8
    atol: float = 1e-8
    mxstep: int = 10_000

    # training params, not relevant for Nathan
    T: int = 64
    alpha: float = 2.0
    # algorithm: str = "short"  # Options: "short" or "long" (resetting), or "random" for random attempt
    algorithm: str = "long"  # Options: "short" or "long" (resetting), or "random" for random attempt
    # algorithm: str = "random"  # Options: "short" or "long" (resetting), or "random" for random attempt
    if algorithm == "random":
        rand_key_dataset = 33
    loss_type: str = "state"
    lo_A: float = 10.0e-3  # [mm]
    hi_A: float = 40.0e-3  # [mm]

    # amplitude-frequency study and optimal control (all binary initial states)
    study_impulse_type: str = "single_sine_cycle"
    n_A: int = 34  # total number of negative and positive amplitude values
    A_min: float = 11.0e-3  # minimum absolute amplitude [m]
    A_max: float = 40.0e-3  # maximum absolute amplitude [m]
    n_f: int = 34  # number of frequency values to sample
    f_min: float = 20.0  # [Hz]
    f_max: float = 40.0  # [Hz]
    sigma_A: float = 8.0e-3  # amplitude uncertainty [m]
    sigma_f: float = 8.0  # frequency uncertainty [Hz]
    policy_mu0: tuple[int, int] = (7, 8)  # initial (frequency index, amplitude index)
    policy_iters: int = 100  # maximum policy-iteration steps


@dataclass(frozen=True)
class OutputConfig:
    """State classification and plotting choices."""

    state_identification_threshold: float = 15e-3
    force_arrival_threshold_fraction: float = 0.05
    plot_potential: bool = True
    plot_responses: bool = True
    compare_endpoint_forces: bool = True
    export_importants_single_run: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    """Top-level simulation configuration."""

    Variabs: VariablesConfig = field(default_factory=VariablesConfig)
    Sprvsr: SupervisorConfig = field(default_factory=SupervisorConfig)
    Output: OutputConfig = field(default_factory=OutputConfig)


CFG = ExperimentConfig()
