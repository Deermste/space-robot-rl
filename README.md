<h1 align="center">Benchmarking Deep Reinforcement Learning With Runtime Safety Monitoring for Cartesian Path Tracking of Free-Floating Space Robot Manipulators</h1>

<p align="center">
  <b>Patrick S. Ermisch</b> &nbsp;·&nbsp; <b>Eric Guiffo Kaigom</b><br/>
  Frankfurt University of Applied Sciences, Germany<br/>
  <i>IEEE Access</i>, 2026 &nbsp;·&nbsp; open access &nbsp;·&nbsp; <a href="https://doi.org/10.1109/ACCESS.2026.3757296">doi:10.1109/ACCESS.2026.3757296</a>
</p>

<p align="center">
  <a href="https://ieeexplore.ieee.org/document/11812905">Paper</a> &nbsp;|&nbsp;
  <a href="#citation">BibTeX</a> &nbsp;|&nbsp;
  <a href="results/benchmark_v2/analysis/">Result tables</a> &nbsp;|&nbsp;
  <a href="#6-reproducing-the-results">Reproduce</a> &nbsp;|&nbsp;
  <a href="#5-limitations">Limitations</a>
</p>

<p align="center">
  <img src="Figures/readme/teaser.gif" alt="Tuned PPO agent tracking a half circle with a free-floating space robot" width="100%"/>
</p>

**Figure 1.** Tuned PPO policy tracking a half circle with the end effector of a free-floating space robot (seed 0, the run with the median accuracy of its configuration). (a) Simulation, rendered from the logged states; the dotted outline marks the base at $t = 0$. (b) End-effector tracking error. (c) Yaw angle of the unactuated base, which the policy keeps within ±1.5°.

## Abstract

With its thrusters switched off, a space robot has nothing to push against: every motion of the manipulator displaces and rotates the spacecraft base, and the end effector drifts away from its target. We study whether continuous-action deep reinforcement learning can learn Cartesian path tracking under this dynamic coupling, and how reliably. Six algorithms from the MATLAB Reinforcement Learning Toolbox (PPO, TRPO, PG, DDPG, TD3, SAC) are trained under identical conditions on a 4-DOF manipulator mounted on an unactuated base, simulated in Simscape Multibody, with ten seeds per configuration and runtime monitors for contacts and joint limits. With default hyperparameters, only TRPO completes all ten training runs without a terminated evaluation episode; the other agents fail in 40–80 % of the runs. A PPO configuration tuned in a coordinate-wise grid search is equally reliable and attains the lowest tracking error, although the difference to TRPO is not significant on the seed level. Both reliable agents keep their success rate under sensor noise, reduced torque limits, disturbance torques, and perturbed inertial parameters without retraining.

## 1. Problem formulation

A free-floating space robot consists of a spacecraft base, which is not actuated, and a manipulator with joint angles $\mathbf{q}$. Without external forces and with zero initial momentum, conservation of linear and angular momentum couples the base twist $\boldsymbol{\nu}_b$ to the joint velocities, and the end-effector velocity follows from the generalized Jacobian $\mathbf{J}^*$ [1]:

```math
\mathbf{H}_b(\mathbf{q})\,\boldsymbol{\nu}_b + \mathbf{H}_{bm}(\mathbf{q})\,\dot{\mathbf{q}} = \mathbf{0}
\quad\Longrightarrow\quad
\dot{\mathbf{x}}_e = \underbrace{\left(\mathbf{J}_m - \mathbf{J}_b\,\mathbf{H}_b^{-1}\mathbf{H}_{bm}\right)}_{\mathbf{J}^*(\mathbf{q},\ \text{masses},\ \text{inertias})}\,\dot{\mathbf{q}} .
```

Unlike the Jacobian of a fixed-base robot, $\mathbf{J}^*$ depends on the masses and inertias of all bodies. Model-based controllers built on it therefore require accurate inertial parameters, which change with fuel consumption and grasped payloads, and they must avoid dynamic singularities whose location depends on the mass distribution [2]. Figure 3 illustrates the size of the effect for the robot studied here.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="Figures/readme/setup_dark.png"/>
    <img src="Figures/readme/setup_light.png" alt="Problem setup" width="100%"/>
  </picture>
</p>

**Figure 2.** Task (top view; base displacement and rotation exaggerated). The base ($m_b = 30$ kg, $I_b = 6$ kg m²) carries four revolute joints with parallel axes and links of length $l = 1$ m ($m_l = 2$ kg). The end effector $\mathbf{p}_e$ must follow a half circle $\mathbf{p}_\mathrm{ref}(t)$ with center $\mathbf{c}$ and radius $r = 0.5$ m in $T = 8.5$ s, starting from the stretched arm. The policy commands the joint torques $\tau_i$, $|\tau_i| \le 2$ N m; the base pose (position and yaw $\psi$ of frame $\{B\}$ relative to $\{W\}$) is not controlled.

<p align="center">
  <img src="Figures/readme/coupling.gif" alt="Joint motion planned for a fixed base, executed on the free-floating robot" width="100%"/>
</p>

**Figure 3.** Dynamic coupling. The translucent robot executes a joint trajectory planned for a *fixed* base, which tracks the reference exactly. Applied to the free-floating robot, the same joint trajectory rotates the base by 13°, and the end effector ends 83 cm from the target. The joints follow the trajectory ideally; the base motion is obtained from momentum conservation, which reproduces the Simscape base trajectory to within 0.01 mm. The figure illustrates the coupling and is not a baseline of the study.

## 2. Method

### 2.1 Simulation environment

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="Figures/readme/pipeline_dark.png"/>
    <img src="Figures/readme/pipeline_light.png" alt="Closed loop of agent and environment" width="95%"/>
  </picture>
</p>

**Figure 4.** Closed loop. The robot is described in [`SpaceRobot.urdf`](SpaceRobot.urdf) and simulated in Simscape Multibody with zero gravity; the base is attached to the world by an unactuated 6-DOF joint. The agent acts every 0.1 s; the plant is integrated with a fixed step of 0.01 s.

The observation $\mathbf{o}_t \in \mathbb{R}^{23}$ contains the end-effector position and velocity errors $\mathbf{e}_p, \mathbf{e}_v$, the linear and angular base velocities $\mathbf{v}_b, \boldsymbol{\omega}_b$, the joint positions and velocities $\mathbf{q}, \dot{\mathbf{q}}$, and the base orientation error $\mathbf{e}_\mathrm{ori}$. The action $\mathbf{a}_t = \boldsymbol{\tau}_t \in [-2, 2]^4$ N m is the vector of joint torques.

### 2.2 Reward

```math
r_t = \frac{1}{C}\left(r^\mathrm{prog}_t + r^\mathrm{bonus}_t - c_t\right),
\qquad
r^\mathrm{prog}_t = k_p \max\!\left(0,\ \|\mathbf{e}_{p,t-1}\| - \|\mathbf{e}_{p,t}\|\right),
\qquad
r^\mathrm{bonus}_t = k_b \exp\!\left(-\|\mathbf{e}_{p,t}\|^2/\sigma^2\right),
```

```math
c_t = W_p\|\mathbf{e}_p\|^2 + W_v\|\mathbf{e}_v\|^2 + W_\mathrm{ori}\|\mathbf{e}_\mathrm{ori}\|^2 + W_\omega\|\boldsymbol{\omega}_b\|^2 + W_{v_b}\|\mathbf{v}_b\|^2 + W_u\|\boldsymbol{\tau}_t\|^2 + W_\Delta\|\boldsymbol{\tau}_t - \boldsymbol{\tau}_{t-1}\|^2 .
```

An episode terminates on a detected contact, a joint-limit violation (±85° for joint 1, ±170° for joints 2–4), an end-effector error above 10 m, or a non-finite signal. The terminal reward $r_k = -(N - k + 1)$ with $N = 85$ charges −1 for the terminal step and for every remaining step, so that early termination cannot reduce the accumulated cost.

**Table 1.** Reward parameters (`benchmarkConfig`).

| $W_p$ | $W_v$ | $W_\mathrm{ori}$ | $W_\omega$ | $W_{v_b}$ | $W_u$ | $W_\Delta$ | $k_p$ | $k_b$ | $\sigma$ | $C$ |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 150 | 25 | 200 | 8 | 2 | 0.02 | 0.06 | 10 | 0.05 | 0.02 m | 500 |

### 2.3 Algorithms and training protocol

| | On-policy | Off-policy |
|---|---|---|
| **Stochastic policy** | PG (REINFORCE) [3], TRPO [4], PPO [5] | SAC [6] |
| **Deterministic policy** | — | DDPG [7], TD3 [8] |

- **Default configurations.** All six agents use the MATLAB R2026a default hyperparameters and default networks with two hidden layers of 128 units.
- **Tuned PPO.** A PPO configuration from a coordinate-wise grid search (one training run per candidate, carried out on an earlier version of the model): Gaussian policy and value network with 2 × 128 ReLU units and no tanh layer on the policy mean, actor/critic learning rates $10^{-3}$ / $5 \cdot 10^{-4}$, $\gamma = 0.995$, experience horizon 1024, mini-batch 256, 10 epochs, entropy weight $10^{-3}$, gradient threshold 1.
- **Training.** 1000 episodes per run, initial joint angles drawn uniformly within ±1°, **10 seeds** per configuration (70 runs). Every agent file stores the configuration, the Git commit, and a checksum of the model.

### 2.4 Evaluation protocol and statistics

Each trained agent is evaluated deterministically on 31 episodes: one from the nominal pose and 30 from fixed random initial states within ±1°, identical for all agents. A run is **successful** if none of its 31 episodes terminates. Reliability is reported over all runs; accuracy only over the successful runs, with per-run KPIs averaged over the 30 random episodes:

```math
K_2 = \frac{1}{M}\sum_{j=1}^{M} \|\mathbf{e}_p(t_j)\|^2 ,
\qquad
K_4 = \frac{1}{M}\sum_{j=1}^{M} \|\mathbf{e}_\mathrm{ori}(t_j)\| ,
```

with $M$ samples of 0.01 s per episode. Success counts are compared with Fisher's exact test, KPIs with the Mann–Whitney U test on the seed level (one value per run; only configurations with at least four successful runs), both against TRPO with Holm correction. All nine KPIs are listed in [`results/benchmark_v2/analysis/`](results/benchmark_v2/analysis/).

## 3. Results

### 3.1 Reliability

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="Figures/readme/results_dark.png"/>
    <img src="Figures/readme/results_light.png" alt="Reliability and accuracy" width="100%"/>
  </picture>
</p>

**Figure 5.** (a) Share of successful runs with 95 % Clopper–Pearson intervals (10 seeds each). (b) $K_2$ of every successful run; bars mark the median.

Only TRPO among the default configurations succeeds in all ten runs, as does the tuned PPO. The success rate of TRPO is significantly higher than that of PG ($p = 0.0036$), default PPO ($p = 0.012$), and DDPG ($p = 0.033$); against TD3 ($p = 0.065$) and SAC ($p = 0.087$) the difference is not significant (Fisher's exact test, Holm-corrected over the five default agents). For the default agents, success depends on the seed: identical algorithms and hyperparameters either learn the task or terminate most of their evaluation episodes (Figure 6).

### 3.2 Tracking accuracy

**Table 2.** Accuracy of the successful runs (mean ± standard deviation over runs) and training time per run.

| Configuration | Successful runs | $K_2$ (m²) | $K_4$ | Training time (min) |
|---|:---:|:---:|:---:|:---:|
| PPO (tuned) | 10/10 | **0.0041 ± 0.0023** | **0.021 ± 0.016** | 9.2 ± 0.6 |
| TRPO | 10/10 | 0.0145 ± 0.0196 | 0.026 ± 0.009 | 11.3 ± 0.7 |
| SAC | 6/10 | 0.2168 ± 0.1098 | 0.144 ± 0.092 | 35.2 ± 0.4 |
| TD3 | 5/10 | 0.0886 ± 0.0560 | 0.098 ± 0.080 | 29.1 ± 1.4 |
| DDPG | 4/10 | 0.1599 ± 0.0919 | 0.353 ± 0.171 | 24.3 ± 0.2 |
| PPO | 3/10 | 0.0134 ± 0.0081 | 0.050 ± 0.014 | 8.4 ± 0.7 |
| PG | 2/10 | 0.0177 ± 0.0036 | 0.030 ± 0.011 | 6.9 ± 1.3 |

The tuned PPO attains the lowest mean tracking error, about a factor of 3.5 below TRPO. With ten runs each, the difference is not significant ($K_2$: $p = 0.089$; $K_4$: $p = 0.045$ uncorrected; none of the seven tested KPIs is significant after Holm correction). The successful runs of SAC, TD3, and DDPG track significantly less accurately than TRPO ($K_2$, Holm-corrected $p < 0.01$). Default PPO and PG were not tested because they have fewer than four successful runs.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="Figures/readme/paths_dark.png"/>
    <img src="Figures/readme/paths_light.png" alt="End-effector paths of all trained agents" width="100%"/>
  </picture>
</p>

**Figure 6.** End-effector paths of all 70 trained agents from the nominal start pose, one line per seed. Crosses mark terminated episodes, mostly at joint limits.

### 3.3 Robustness to unseen perturbations

All 70 agents were re-evaluated under conditions not seen in training, without retraining.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="Figures/readme/stress_dark.png"/>
    <img src="Figures/readme/stress_light.png" alt="Successful runs under perturbations" width="90%"/>
  </picture>
</p>

**Figure 7.** Number of successful runs (out of 10) per configuration and test condition. Sensor noise: Gaussian, standard deviation 0.005, on all observations. Disturbance: 2 N m on joints 1 and 2 for 0.5 s. Inertial parameters: masses, inertias, and joint damping scaled by 1.5. Combined: all perturbations at once.

TRPO and the tuned PPO remain successful in every run under every condition.

### 3.4 Second reference path and reward design

- **Piecewise-linear path.** Retrained with 10 seeds and unchanged hyperparameters and reward weights, the tuned PPO and TRPO succeed in 10/10 runs and default PPO in 1/10. The tuned PPO again attains a lower tracking error than TRPO ($K_2$ = 0.0059 vs. 0.0125 m²), but the difference is not significant after Holm correction over the seven tested KPIs (uncorrected Mann–Whitney $p$ between 0.026 and 0.038 for $K_1$ to $K_3$).
- **Reward ablation and sensitivity** (5 seeds per variant). The weights $W_p$ and $W_\mathrm{ori}$ have the largest effect. When these weights are halved or doubled, TRPO succeeds in every run and keeps the lowest tracking error of TRPO, default PPO, and SAC; the order of default PPO and SAC changes between the variants and rests on few successful runs ([`results/analysis_partC/`](results/analysis_partC/)).

## 4. Safety monitoring

| Monitor | Mechanism | Action |
|---|---|---|
| Contact | Minimum distance between non-adjacent bodies from the URDF collision geometry, every agent step | Warning below $d_\mathrm{safe} = 2$ cm; on contact, torques set to zero and episode terminated |
| Joint limits | ±85° (joint 1), ±170° (joints 2–4) | Episode terminated |
| Momentum | Total linear momentum of the system, as a physical consistency check | Logged; below $10^{-6}$ N s for TRPO and tuned PPO |
| Torque bound (offline) | Simulink Design Verifier on the torque saturation of the actuation path with an unconstrained input; policy and plant are not part of the model ([`models/verify_tau.slx`](models/verify_tau.slx)) | No counterexample for $\lvert\tau_i\rvert \le \tau_\mathrm{max}$ |

## 5. Limitations

- **Simulation only.** No hardware experiments; sim-to-real transfer is not addressed.
- **Planar task.** All joint axes are parallel, so the motion is planar; one robot, one torque limit, and two reference paths are studied.
- **Unequal tuning effort.** Five algorithms run with default hyperparameters, and only PPO is tuned. The comparison ranks default configurations; it does not show which algorithm performs best after tuning.
- **Sample size.** Ten seeds give wide confidence intervals on success rates (Figure 5a), and accuracy is compared on as few as two successful runs for some configurations.
- **No classical baseline.** The study compares RL algorithms with each other, not with model-based controllers.
- **Runtime monitoring, not verification.** The monitors detect violations and terminate the episode; closed-loop stability, task completion, and collision avoidance of the full model are not formally verified.
- **Narrow initial-state distribution.** Training and evaluation start within ±1° of the nominal pose.

## 6. Reproducing the results

The code requires MATLAB R2026a with Simulink, Simscape Multibody, and the Reinforcement Learning, Parallel Computing, Statistics and Machine Learning, and Robotics System Toolboxes. Simulink Design Verifier is only needed for the offline torque-bound check.

```matlab
startup            % adds the project root and src/ to the path (once per session)
runBenchmark       % main benchmark: 70 training runs, evaluation, analysis
runPartC           % stress tests, piecewise-linear path, reward ablation and sensitivity
makeFigures        % data-driven figures of the paper
makeReadmeMedia    % figures and animations of this page
```

The campaign scripts are resumable; finished runs and evaluation files are skipped. The 70 training runs take about 21 h in total, or about 3.5 h with six parallel workers. Progress can be followed from a second session with `campaignStatus("benchmark_v2")`.

<details>
<summary><b>Analysis and single-agent evaluation</b></summary>
<br/>

```matlab
R = analyzeBenchmark("benchmark_v2");                          % nominal conditions
R = analyzeBenchmark("benchmark_v2", Condition="noise");       % one stress test
T = analyzeVariants(["abl_wp0","abl_wori0"], ["W_p = 0","W_ori = 0"], Seeds=0:4);

f = trainOne("PPO", "optimized", 0, Campaign="test");          % results/test/agents/PPO_optimized_s0.mat
Q = [zeros(4,1), evalInitStates(30, 1.0, 2026)];               % nominal pose + 30 random initial states
T = evaluateAgent(f, Q);                                       % one row per episode with K1-K9
T = evaluateAgent(f, Q, Condition="reduced_sat", Config=struct('tau_sat_scale', 0.75));
```

Evaluation runs through the RL environment. A plain `sim('SpaceRobot')` ignores the isDone signal and does not terminate an episode on a contact or joint-limit violation. All parameters are set in `benchmarkConfig`; single values can be overridden, e.g. `benchmarkConfig('traj', "linear", 'reward.wori', 400)`.

</details>

<details>
<summary><b>Model details</b></summary>
<br/>

| Body | Mass | Principal moments of inertia |
|------|:----:|:----------------------------:|
| Base (1 m cube) | 30 kg | 6 kg m² |
| Each arm link (1 m, radius 5 cm) | 2 kg | 0.2 kg m² (about the center of mass) |

These are the totals of each body. In the Simulink model, part of the mass sits in the visual geometry blocks, so `setupSpaceRobotEnv` splits the totals between the inertia and the geometry blocks (`benchmarkConfig`, `cfg.version = 2`). Agent files of the earlier configuration are converted by `upgradeConfig`.

| Parameter | Value |
|-----------|-------|
| Solver | fixed-step ode4, 0.01 s |
| Agent sample time | 0.1 s |
| Episode | 8.5 s (85 agent steps) |
| Reference | half circle, $r = 0.5$ m, center (4, 0) m |
| Torque limit | 2 N m |
| Joint damping | 1.5 N m s/rad |
| Contact warning distance | 2 cm |

</details>

<details>
<summary><b>Repository structure</b></summary>

```
space-robot-rl/
|-- SpaceRobot.slx                  # Simulink model (robot, RL environment, monitors)
|-- SpaceRobot.urdf                 # Robot description (kinematics and inertia)
|-- startup.m                       # Sets the MATLAB path (root + src/)
|-- src/
|   |-- env/                        # benchmarkConfig, setupSpaceRobotEnv, referenceTrajectory,
|   |                               # localResetFunction, upgradeConfig, collisionCheckWrapper
|   |-- training/                   # runBenchmark, runPartC, partCJobs, runCampaign, trainOne,
|   |                               # buildBenchmarkAgent, campaignStatus, progressLogger, appendRunLog
|   |-- kpi/                        # evaluateAgent, evaluateCampaign, evalInitStates,
|   |                               # computeKPIsFromLogs, analyzeBenchmark, analyzeVariants, makeFigures
|   |-- viz/                        # makeReadmeMedia (figures and animations of this page)
|   |-- bo/                         # Bayesian hyperparameter optimization scripts
|   `-- utils/                      # parametrizeSpaceRobotModel, prepareWorker, runMeta, ...
|-- results/<campaign>/             # benchmark_v2, twoseg, abl_*, sens_*, r24b_*
|   |-- agents/                     # <AGENT>_<mode>_s<seed>.mat (with cfg, stats, meta)
|   |-- eval/                       # <condition>.csv, one row per agent and evaluation episode
|   |-- analysis/                   # tables (CSV, LaTeX) and test results
|   `-- runs.csv                    # wall-clock time of each run
|-- results/analysis_partC/         # ablation, sensitivity, and ranking tables
|-- models/                         # verify_reward.slx, verify_tau.slx (verification models)
|-- SavedAgents/                    # agents and BO results of the 2025 study (earlier model version)
`-- Figures/                        # figures (readme/: generated by makeReadmeMedia)
```

`src/training/SpaceRobotDynamic.m`, `src/training/perAgent/`, `src/kpi/calculate_kpi*.m`, and `SavedAgents/` belong to the earlier 2025 study and are kept for reference.

</details>

## Citation

```bibtex
@article{ermisch2026benchmarking,
  title   = {Benchmarking Deep Reinforcement Learning With Runtime Safety Monitoring
             for Cartesian Path Tracking of Free-Floating Space Robot Manipulators},
  author  = {Ermisch, Patrick S. and Guiffo Kaigom, Eric},
  journal = {IEEE Access},
  volume  = {14},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3757296}
}
```

## References

1. Y. Umetani and K. Yoshida, "Resolved motion rate control of space manipulators with generalized Jacobian matrix," *IEEE Trans. Robot. Autom.*, vol. 5, no. 3, pp. 303–314, 1989.
2. S. Dubowsky and E. Papadopoulos, "The kinematics, dynamics, and control of free-flying and free-floating space robotic systems," *IEEE Trans. Robot. Autom.*, vol. 9, no. 5, pp. 531–543, 1993.
3. R. J. Williams, "Simple statistical gradient-following algorithms for connectionist reinforcement learning," *Machine Learning*, vol. 8, pp. 229–256, 1992.
4. J. Schulman, S. Levine, P. Moritz, M. I. Jordan, and P. Abbeel, "Trust region policy optimization," in *Proc. ICML*, 2015.
5. J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," arXiv:1707.06347, 2017.
6. T. Haarnoja, A. Zhou, P. Abbeel, and S. Levine, "Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor," in *Proc. ICML*, 2018.
7. T. P. Lillicrap et al., "Continuous control with deep reinforcement learning," in *Proc. ICLR*, 2016.
8. S. Fujimoto, H. van Hoof, and D. Meger, "Addressing function approximation error in actor-critic methods," in *Proc. ICML*, 2018.

## License

This work is licensed under the [Creative Commons Attribution-NoDerivatives 4.0 International License](https://creativecommons.org/licenses/by-nd/4.0/). It may be shared and used, including commercially, with attribution; modified versions may not be distributed.
