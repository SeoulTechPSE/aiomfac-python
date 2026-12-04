# Changelog

## v1.4.0 (2026-12)

First release from `main` since v1.3.0. It contains the viscosity fixes released on the maintenance line as v1.3.1
(Zenodo 10.5281/zenodo.24246022) and v1.3.2 (10.5281/zenodo.24246997), and the later work on `main`: phase diagrams and
ZPF tracing, `aiomfac-diagram`, near-critical liquids, ammonium sulfate-nitrate double salts, solver speed-ups. The
folder `papers/paper1_viscosity/` holds the material of the paper "Evaluating a structure-based viscosity pipeline for
organic aerosol" (Yoo, in preparation), with notebooks 01-15 rerun with this code (notebook 15, new: organic-inorganic
mixing rule for the organic-rich liquid of ambient particles). Compared with v1.3.2, its results differ only in the
deliquescence RH of the ammonium sulfate-nitrate mixtures (double salts; notebook 06) and in onset RHs of notebook 11
(at most 0.01). The ambient PM2.5 point values are still not included.

- Fix: `sr_terms` cached psi and the residual reference per temperature only (since the speed-up of the AIOMFAC
  terms), so an in-place change of `parA` (parameter-sensitivity analyses) silently kept the old values. The cache is
  now tied to a snapshot of `parA` and discarded when it changes; regression test in `tests/test_sr.py`.
- `PhaseEquilibrium.tpd_critical` (1e-5), `tpd_critical_dist` (0.1): a near-critical incipient liquid (tiny TPD,
  trial phase close to a current liquid) is not split off; the state is converged with a message. Solver benchmark:
  14 of 21 failed points converge (6 before), converged points unchanged.
- `diagram.check_topology` (`BoundaryCurves.check_topology`), `diagram.trace_until_clean` (ZPF tracing repeated
  around the findings of the check), `trace_zpf(probe_at=...)`; snapped invariant lines horizontal as a whole, with
  their junctions at the invariant RH.
- Phase diagrams count a near-critical incipient liquid (`PhaseEquilibriumResult.near_critical`, `n_incipient`);
  `check_topology` reports short sloped pieces at junctions as warnings (`minor`); `trace_until_clean` has a
  per-round time budget, does not probe a finding twice and returns the round with the fewest findings. UHAERO 2007
  Fig. 9 recomputed (report, README): failed solves 68/27/150/77 -> 3/0/43/1.
- `aiomfac-diagram` (`aiomfac_py.pipeline`): phase diagrams from configuration files (map, lines, check, plot;
  resumable); examples in `examples/diagrams/`, UHAERO 2007 configurations in `tools/configs/`.
- Faster AIOMFAC evaluation (same results to round-off): SR temperature-only terms cached per system, MR sums
  vectorized; 0.48 -> 0.29 ms per evaluation in the UHAERO 2007 organic systems, solves about 20 % faster.
- `PhaseEquilibrium.warm_project` (default 0.2): a warm start whose component totals differ from the feed (the
  neighbour at another composition, as passed by the phase-diagram tracing) is scaled onto the feed instead of being
  discarded.
- `phase_map(..., workers=N)` and `trace_boundaries(..., method="zpf", workers=N)`: forked processes (see
  docs/phase_diagrams.md 7); `tools/uhaero2006_figures.py`, `uhaero2007_figures.py`: `--workers N`.
- `tools/solver_bench.py`: solver benchmark on fixed points of the UHAERO 2007 organic diagrams.
- ZPF tracing (`method="zpf"`): invariant lines are detected and set to the invariant RH* (root of the stability of
  the appearing phase next to the imposed lower state, warm-started; RH* pooled per pair of states; `invariants=True`).
  UHAERO 2007 Y = 0.85 pair 1: the 4L | 3L+C line at RH 0.177836, flat (see docs/phase_diagrams.md 6.5a).
- `PhaseEquilibrium.fallback_first` (default `True`): a solve that does not converge is repeated with the
  `fallback_inner` methods right away, before the cold restart and the liquid exchange; in the UHAERO 2007 organic
  diagrams 13 of 70 sampled failures converge within the 20 s limit (2 before), converged solves are unchanged.
- `PhaseEquilibrium.rand_stall_iterations` (default `None`): the "rand" iteration is given up after that many
  consecutive short steps, so that the fallback starts sooner (opt-in; see docs/phase_equilibrium.md 5.2a).
- `trace_boundaries(..., method="zpf")`: seeds between neighbouring traces whose states differ by two or more
  phases are found by halving the segment (`seed_subdivide`), and solids that occur on no trace are included; in the
  UHAERO 2007 Y = 0.85 diagrams (traces every 0.1 in X) the boundary pieces missing against the state tracing fall
  from 17, 15, 6, 4 to 1, 3, 0, 4. A final region-consistency check seeds lines between neighbouring solves whose
  states differ with no line between them (`consistency_rounds`, `consistency_k`, `consistency_radius`,
  `consistency_max`, `consistency_time`); with it 1, 2, 0, 3 pieces remain missing.
- **Fix, aquelec mixing rule** (`aquelec_viscosity`): ion molalities were multiplied by
  `lambda = w_w / (w_w + sum w_org)` as printed in Lilek and Zuend (2022) Eq. (20); the paper's own definition
  (`m_i,aquelec = n_i / W_w`) and the Fortran need division by lambda. Changes log10 eta by up to 0.022 for water +
  glycerol + NaCl (more for organic- and salt-rich mixtures); verified against the AIOMFAC-web v3.14 output.
- **New option `mixing="mole_fraction"`** for `organic_mixture_viscosity`, `aquelec_viscosity`, `aquorg_viscosity`:
  the mole-fraction mixing rule that AIOMFAC-web v3.14 reports. Default stays `"g2020"`. Reproduces the v3.14 output
  for seven ion-free binaries and for water + glycerol + NaCl (aquelec).

- **Fix, AIOMFAC-VISC organic** (`organic_mixture_viscosity`, and through it `aquelec_viscosity`/`aquorg_viscosity`):
  Gervasi et al. (2020) Eq. 5 was coded with `Q_k` multiplying only the first of its two terms. Mixture viscosities
  change by up to about 0.1 log10 units (e.g. water + sucrose, 10 mol% sucrose: 0.09). After the fix the port
  reproduces the paper's Supplement Table S5 error statistics (new regression test). The glycerol/CRC test now uses a
  log10 tolerance of 0.06 (the corrected model is up to 12 % below those data, as in G2020 Fig. 4a).
- **PEG oligomers** (components with more than one CH2OCH2[PEG] subgroup, 154): the published G2020 equations give
  mixture viscosities orders of magnitude above both pure components (water + PEG-400: up to ~1e38 Pa s). The
  AIOMFAC-web v3.14 workaround (residual term zero, `gamma^C x` capped at 1) is now applied by default through the new
  keyword `peg_treatment="aiomfac_web_v3.14"` of `organic_mixture_viscosity`, `aquelec_viscosity` and
  `aquorg_viscosity`; it matches the v3.14 Fortran to < 1e-12 and cuts the error for water + triethylene glycol from
  1.00 to 0.107 log10 units (Hoga et al., 2018). `peg_treatment=None` restores the published equations. A
  `UserWarning` is issued either way. **Behaviour change** for PEG-containing systems. AIOMFAC-web v3.14's switch to
  the mole-fraction mixing rule for reported viscosities is described in the README, not ported.
- **Solver robustness** (`PhaseEquilibrium`): (i) the stability test discards water-free ionic trial phases (AIOMFAC
  diverges there; `tpd_min_water`), (ii) `max_liquids` defaults to 4 (two organic and two aqueous liquids occur with
  two organics), (iii) a solve that does not converge is repeated with the `rand` and `barrier` inner methods
  (`fallback_inner`), which need no active-set exchange next to a boundary between two solids. In the UHAERO 2007
  diagrams 59 of 60 sampled failures converge; converged states are unchanged. (iv) A solve stopped at
  `max_liquids` with a negative TPD is repeated with one more liquid allowed (`liquid_exchange`); the wrong liquid
  is drained and a different four-liquid state of lower Gibbs energy is found (v) A liquid dried to a water-free "molten
  salt" (outside AIOMFAC) is replaced by the all-solid state; the solve stops as soon as the melt forms (about 35 s
  -> under 1 s). A fallback inner method that raises a linear-algebra error counts as not converged. (vi) The stability test also starts from a very
  concentrated salt composition (water : ions = 0.2): a concentrated acid-sulfate liquid next to NH4HSO4 was missed,
  leaving a local minimum with the solid (2L + NH4HSO4 instead of 3L in the adipic acid/glutaraldehyde diagram).
- `trace_boundaries`: a line end that no other line reaches is extended along its tangent to the first line or edge
  within 12 `h_min`; `label_regions`: a region thinner than the drawn lines is numbered beside its line.
- `trace_boundaries`: local refinement (`refine_rounds`, `refine_at`, ...) where the topology rules are violated;
  new and short lines are checked by fresh solves (minimum Gibbs energy across the line); tips of closed regions are
  joined; a seed along an existing vertical line keeps the part the vertical line does not cover.
- `trace_boundaries(..., method="zpf")` (module `aiomfac_py.zpf`): boundaries traced as zero-phase-fraction lines of
  each solid and liquid (amount where present, saturation index or minus the non-trivial TPD where absent), through
  junctions; `PhaseEquilibriumResult.tpd_nontrivial`.
- `rh_profile(..., refine=tol)`: deliquescence steps located by bisection (drawn vertically); `ionic_strength` in
  the output.
- `trace_boundaries`: line ends that no other line reaches are probed on wider circles (`dangling_rounds`); at a
  bracket between states that differ by two or more phases, each solve is checked against the other side's state
  (restarted from it and restricted to its solids; the lower Gibbs energy is kept).

- **Phase diagram labels and validity** (`aiomfac_py.diagram`): `label_regions` labels the areas enclosed by the
  traced lines (state from the solves inside, incl. the `trace_boundaries` cache); regions too small for their label
  get a number listed outside the axes. `ionic_strength`, `validity_points`, `plot_validity`: dashed line at a
  limiting ionic strength of the ion-containing liquids (default 100 mol/kg), beyond which AIOMFAC extrapolates.
  `trace_boundaries`: missing lines between traces are found by chaining the states of the crossing lines (a line
  crossing the interval no longer hides another one), seeds that bend away from a vertical line are kept, and lines
  traced twice are dropped. Singular lines lying on a traced vertical line are not drawn dotted.

- **Phase diagrams** (`aiomfac_py.diagram`, extra `plot`): phase-boundary tracing in RH by bisection on
  `PhaseEquilibrium` solves (`trace`; equilibrium and metastable modes; non-converged solves are dropped and listed),
  composition–RH maps with refinement in composition where the boundary topology changes (`phase_map`), plotting with
  boundary lines and region colours (`plot_phase_map`), phase composition for pie charts (`pie_composition`). The
  traced deliquescence RH of ten single salts equals `sle.binary_saturation` to 4e-5. Also `rh_profile`,
  `particle_properties` (relative particle mass, pH), `deliquescence_point`, `label_regions`, and for neutral
  mixtures `binary_mixing_curve`, `ternary_lle` (phase diagram from the lower convex hull of the Gibbs energy of
  mixing) and `plot_ternary`. Manual `docs/phase_diagrams.md`, notebook `notebooks/07_phase_diagrams.ipynb`, and the
  figures of Amundson et al. (2006, 2007) with AIOMFAC (`tools/uhaero2006_figures.py`, `tools/uhaero2007_figures.py`).
- **Boundary-line continuation** (`diagram.trace_boundaries`, `BoundaryCurves`, `plot_boundary_curves`): every
  boundary of a phase map is followed in the (x, RH) plane by a predictor (secant) and a corrector (bisection across
  the line), vertical lines included, so the lines are smooth and meet at the junctions;
  `plot_phase_map(..., curves=)` draws them and fills the regions between them.
- **Double salts** (`aiomfac_py.solids`): (NH4)2SO4·2NH4NO3, (NH4)2SO4·3NH4NO3 and NH4HSO4·NH4NO3 as composite
  solids, ln K = sum of the simple salts' ln K (this database, fitted to AIOMFAC) + the solid-state formation reaction
  from Clegg, Brimblecombe and Wexler (1998, Table 2), which does not depend on the solution model.
- `PhaseEquilibrium`: an all-solid state is now the minimum of a linear program over the candidate solids (water
  open), which corrects dry results with a non-optimal assemblage and replaces a liquid-containing result whose
  transformed Gibbs energy is higher than the best all-solid one; saturation indices of dry results come from the
  program. Mutual deliquescence RHs are therefore invariant in the mixing ratio, as the phase rule requires.
- `PhaseEquilibrium`: the charge-balance bracket search of the tangent-plane successive substitution could loop
  forever when an activity coefficient had overflowed; it is now bounded and hands over to the Newton step.

## v1.3.0 (2026-10)

- **Batched activities** (`ExplicitLiquidModel.ln_a_batch`, optional `jax`): `ln_a` for many compositions at one
  temperature through the vectorized JAX transcription of `ad_activity` (compiled once per system, temperature and
  batch size; equal to `ln_a` to round-off, tested for organic, salt, acid-sulfate and carbonate systems). On one CPU
  thread (`tools/bench_batch.py`) it costs 0.2-1.4 microseconds per composition in batches of 1000-10 000, against
  0.1-0.3 ms per `ln_a` call (NumPy), 35-90 microseconds per call of the compiled function, and 3-4 microseconds per
  evaluation of the Fortran AIOMFAC on the same machine.
- **Numba prototype** (`tools/numba_prototype.py`): the short-range term for water + organics as one compiled loop
  kernel, 2.3 microseconds per binary evaluation (Fortran level), as an estimate of what a compiled core would gain.
- **Solid data**: Mg(NO3)2·6H2O had a placeholder ln K0 = 0 without an anchor, which kept the crystal stable up to
  RH ~ 1; it is now anchored to its 25 °C solubility (4.80 mol/kg), giving a deliquescence RH of 0.554 at 298 K
  (measured 0.529).
- **Bicarbonate systems vs. Fortran** (documentation and tests only): the differences from the Fortran code in
  bicarbonate systems without sulfate come from the Fortran `Gammas()`, which refreshes the sum of ion molalities
  only for bisulfate systems. With that line corrected, the Fortran results agree with this port to the printed
  digits; the earlier explanation (catastrophic cancellation) was wrong. A test against the corrected values is added.

## v1.2.0 (2026-10)

- **Gibbs-function liquids** (`aiomfac_py.gibbs_model`, optional `jax`): `GibbsLiquidModel` uses ln a = ∇g and the exact
  Hessian ∇²g of a JAX function g(n) = G/RT (excess-Gibbs-energy surrogates of AIOMFAC); gradient, forward-over-reverse
  Hessian and Hessian-vector product are jit-compiled once and reused (temperature as an argument, shared caches,
  optional persistent cache). `PhaseEquilibrium(..., liquid_model=...)` accepts such a model (also for child problems).

## v1.1.0 (2026-10)

New solvers on top of the validated activity-coefficient model (the AIOMFAC port itself is unchanged from v1.0.1):

- **Solid–liquid equilibrium** (`aiomfac_py.sle`, `aiomfac_py.solids`): primal–dual active-set solver with K_sp(T) and a
  hydrate database; acid sulfates (H+/HSO4-, NH4HSO4, letovicite and Na acid salts, with the thermodynamic constants of
  Clegg et al., 1998); carbonate and hydroxide solids with internal HCO3-/OH- speciation; NH3, HNO3, HCl and CO2 gas
  phases in open (fixed partial pressure) and closed (ideal gas) modes.
- **Combined liquid–liquid–solid(–gas) equilibrium** (`aiomfac_py.phase_equilibrium.PhaseEquilibrium`):
  transformed Gibbs-energy minimization with explicit speciation (HSO4-, HCO3-, OH-, CO2(aq) as species),
  tangent-plane stability tests for new liquids, solids by an active set, RH continuation with warm starts;
  Newton inner solver (split Hessian with reuse, or an exact Hessian by automatic differentiation with the optional
  `ad` extra, `hess_scheme="ad"`) and a RAND-type inner solver in logarithmic amounts (`inner_method="rand"`).
  Liquids that contain only water after trace removal are dropped.
- **Main tool** (`aiomfac-tool`, `aiomfac_py.tool`): one entry point for the SLE, LLE, combined and gas–particle
  calculations, selected by mode and engine flags in a TOML case file, with CSV/JSON output; user manual in
  `docs/user_manual.md` and example cases in `examples/cases/`.
- Documentation fixes (Gervasi et al., 2020, author list).

The LLE solver (`aiomfac_py.lle`) and the new equilibrium solvers are verified against analytical cases, against each
other and against published phase diagrams, not against the Fortran model (which has no equivalent solver).

## v1.0.1 (2026-10-04)

Metadata release (Zenodo DOI 10.5281/zenodo.23137735); code identical to v1.0.0.

## v1.0.0

First public release: pure-Python port of AIOMFAC (AIOMFAC-web v3.14), validated term by term against an instrumented
Fortran build; S2AS SMILES-to-subgroup conversion, LLE solver, AIOMFAC-VISC and the Armeli et al. (2023) ML Tg predictor.
