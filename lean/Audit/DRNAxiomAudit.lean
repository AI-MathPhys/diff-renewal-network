import DRN

/-!
# Axiom & Sorry Audit for `DRN` (All 13 Manuscript Results)

Running `lake env lean Audit/DRNAxiomAudit.lean` verifies that EVERY formal proposition,
theorem, and corollary in *"Differentiable renewal networks for learning interpretable
non-Markovian dynamics"* (arXiv:2612.16195) depends strictly on Lean's standard logical axioms
(`[propext, Classical.choice, Quot.sound]`) with ZERO `sorryAx` and ZERO custom axioms.
-/

-- Layer 1: Reusable MathlibExt Foundations
#print axioms DRN.metzler_colSumZero_exp_stochastic
#print axioms DRN.blockDRN_occupation_colStochastic
#print axioms DRN.gershgorin_metzler_re_nonpos
#print axioms DRN.perron_frobenius_colStochastic_irreducible
#print axioms DRN.perron_frobenius_colStochastic_irreducible_complex
#print axioms DRN.klDiv_nonneg
#print axioms DRN.avg_kl_eq_js_iff
#print axioms DRN.minimax_kl_ge_js
#print axioms DRN.isometry_transpose_norm_le
#print axioms DRN.halfCone_projection_dist_sq
#print axioms DRN.mixedErlang_moments
#print axioms DRN.mixedErlang_integral_moments
#print axioms DRN.mixedErlang_laplace_eq_one_sub_mul_survival
#print axioms DRN.mixedErlang_cvSq_ge_inv_cap
#print axioms DRN.sequentialCoxian_exit_density
#print axioms DRN.transfer_gauge_invariance
#print axioms DRN.matrix_determinant_lemma_rank1
#print axioms DRN.cayley_hamilton_unobs_eq
#print axioms DRN.kalman_four_block_resolvent_B
#print axioms DRN.kalman_four_block_resolvent_C
#print axioms DRN.hasDerivAt_matrix_inv_entry

-- Proposition 1 (prop:race) & Proposition 2 (prop:hyper_race)
#print axioms DRN.racePoly_top_coeff_pos
#print axioms DRN.prop_race_compilation
#print axioms DRN.race_realization_dim_ge
#print axioms DRN.prop_race_real_analytic
#print axioms DRN.uniform_cap_graph_states
#print axioms DRN.prop_hyper_race_multilinear
#print axioms DRN.prop_hyper_race_block_coxian
#print axioms DRN.hyper_race_compression_ratio
#print axioms DRN.prop_hyper_race_arbitrary_burstiness

-- Proposition 3 (prop:talbot)
#print axioms DRN.schur_matrix_invertible
#print axioms DRN.prop_talbot_schur_reduction
#print axioms DRN.prop_talbot_woodbury_resolvent
#print axioms DRN.hasDerivAt_schur_resolvent
#print axioms DRN.hasDerivAt_full_resolvent
#print axioms DRN.erlangCycle_spectrum_complete
#print axioms DRN.erlangCycle_eigenvalue_phase_identity
#print axioms DRN.erlangCycle_max_sector_angle
#print axioms DRN.midpoint_kernel_horizontal_bound
#print axioms DRN.midpoint_kernel_vertical_bound
#print axioms DRN.prop_talbot_geometric_convergence
#print axioms DRN.talbot_contour_exists_for_any_sector
#print axioms DRN.weideman_talbot_explicit_certificate

-- Proposition 4 (prop:memory) & SI A.4 (Effective Age & Non-Commutativity)
#print axioms DRN.signChain_mean_and_lag_corr
#print axioms DRN.single_visit_law_invariant
#print axioms DRN.single_visit_law_invariant_measure
#print axioms DRN.prop_memory_return_covariance
#print axioms DRN.prop_memory_excess_log_loss
#print axioms DRN.effective_age_ode_solution
#print axioms DRN.effective_age_hazard_scaling
#print axioms DRN.aged_cohort_semigroup_propagation
#print axioms DRN.noncommuting_exp_order_sensitivity

-- Proposition 5 (prop:mean_field)
#print axioms DRN.simplexProj_exists_and_nonexpansive
#print axioms DRN.meanField_mass_conservation
#print axioms DRN.meanField_simplex_invariance
#print axioms DRN.meanField_ode_unique
#print axioms DRN.meanField_global_existence_and_uniqueness
#print axioms DRN.integral_gronwall_bound
#print axioms DRN.dynkin_gronwall_bound
#print axioms DRN.prop_mean_field_hydrodynamic_rate

-- Theorem 1 (thm:balance) & Theorem 2 (thm:gcd)
#print axioms DRN.LocalClock.localClock_Z_maps_to_H
#print axioms DRN.LocalClock.localClock_det_Z_eq
#print axioms DRN.LocalClock.localClock_det_Z_eq_mul_Zrestrict
#print axioms DRN.LocalClock.localClock_pbh_observable
#print axioms DRN.LocalClock.localClock_survival_eq_ratio
#print axioms DRN.LocalClock.localClock_survival_coprime_of_minimal
#print axioms DRN.ClockNetwork.reachable_eq_localReachable
#print axioms DRN.ClockNetwork.reachable_of_local_reachable
#print axioms DRN.ClockNetwork.thm_balance_dimension
#print axioms DRN.thm_balance_dag_criterion
#print axioms DRN.recKer_finrank
#print axioms DRN.thm_gcd_common_survival_zero
#print axioms DRN.thm_gcd_common_survival_zero_irreducible
#print axioms DRN.thm_gcd_identical_clocks
#print axioms DRN.erlang16_three_cycle_occ_dim

-- Theorem 3 (thm:poles) & SI B.5 (Duhamel Defect)
#print axioms DRN.schur_local_transfer_cancellation
#print axioms DRN.schur_nonresonance_at_symmetry
#print axioms DRN.sensitivity_algebraic_identity
#print axioms DRN.renewal_transfer_hasDerivAt
#print axioms DRN.pigeonhole_basis_ne_vec
#print axioms DRN.symmetry_all_nodes_nonvanishing
#print axioms DRN.restored_pole_principal_coeff
#print axioms DRN.symmetric_log_rate_residue
#print axioms DRN.observable_resolvent_not_vanishing_on_real_ker
#print axioms DRN.feasible_simplex_tangent_cone_avoids_roots
#print axioms DRN.kalman_four_block_pole_order_lower_bound
#print axioms DRN.thm_poles_sensitivity_dimension
#print axioms DRN.thm_poles_sensitivity_dimension_full
#print axioms DRN.erlang16_three_cycle_sensitivity_gap
#print axioms DRN.duhamel_defect_identity
#print axioms DRN.duhamel_defect_integrand_hasDerivAt_at_symmetry
#print axioms DRN.helmert_lumpability_vanishing

-- Theorem 4 (thm:bt_distortion) & Corollary 1 (cor:ssm_pruning)
#print axioms DRN.transient_stationary_splitting
#print axioms DRN.bt_riesz_projection_commutation
#print axioms DRN.bt_local_frame_gauge
#print axioms DRN.bt_frozen_frame_derivative
#print axioms DRN.order_r_deriv_regular_at_excluded_pole
#print axioms DRN.restored_pole_not_mem_regular_subspace
#print axioms DRN.finite_subspace_pos_dist
#print axioms DRN.thm_bt_sensitivity_floor_and_blowup
#print axioms DRN.thm_bt_c1_o1_floor
#print axioms DRN.thm_bt_forward_and_sensitivity_obstruction
#print axioms DRN.ssm_diagonal_forward_bound
#print axioms DRN.ssm_rhp_hinf_bound
#print axioms DRN.ssm_nominal_derivative_grouping
#print axioms DRN.ssm_aggregate_residue_nonzero_pole
#print axioms DRN.cor_ssm_pruning_obstruction
#print axioms DRN.ssm_shared_pole_cancellation_counterexample

-- Theorem 5 (thm:pos_sens) & Theorem 6 (thm:converse)
#print axioms DRN.thm_pos_sens_global_simplex_invariance
#print axioms DRN.universal_clock_time_rescaling
#print axioms DRN.hetCoxian_neg_inv_eq
#print axioms DRN.universal_clock_exact_mean_matching
#print axioms DRN.multinomial_nll_score_eq
#print axioms DRN.thm_pos_sens_score_jacobian
#print axioms DRN.thm_pos_sens_fisher_bias_bound
#print axioms DRN.trajectory_exact_closure_bias_slope
#print axioms DRN.trajectory_exact_closure_block_risk
#print axioms DRN.centered_L2_coupling_lower_bound
#print axioms DRN.thm_converse_unconstrained_W2_bound
#print axioms DRN.thm_converse_mixed_erlang_unconditional
#print axioms DRN.thm_converse_mean_matched_bounds
#print axioms DRN.thm_converse_stage_floor
#print axioms DRN.non_metzler_order3_counterexample

-- Theorem 7 (thm:inverse)
#print axioms DRN.renewal_visit_matrix_invertible
#print axioms DRN.renewal_occ_pos_and_simplex
#print axioms DRN.single_prep_linear_system
#print axioms DRN.single_prep_nullspace
#print axioms DRN.single_prep_nonidentifiable_converse
#print axioms DRN.thm_inverse_two_preparations
#print axioms DRN.gamma_aux_strictMono
#print axioms DRN.gamma_log_ratio_strictAnti
#print axioms DRN.thm_inverse_gamma_identifiability
#print axioms DRN.thm_inverse_network_gamma_identifiability
