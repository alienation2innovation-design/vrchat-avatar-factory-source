"""Frozen-parameter plumbing of the Relay eye author: tracked parameter stores and the fail-closed frozen-coverage check.

Every output-affecting number or choice of the eye author is READ through a tracked store (`Tracked`).  The stores start with NO code defaults for anything the frozen
contract is supposed to carry: a key that is missing raises `FrozenParameterMissing`, a `.get(key, default)` with a code default is recorded as DEFAULTED, and every key that is
read is recorded as CONSUMED.  `coverage_problems` then states, closed, whether the run may report PASS:

  * every name of the explicit registry (OUTPUT_AFFECTING_RULES / OUTPUT_AFFECTING_THRESHOLDS) must be in the frozen contract;
  * every key the live stores hold must be in the frozen contract (no code-only value);
  * no key may have been read from a code default.

Rejected 610ff75a / e243db57 used aperture_round_fraction, the liner rule and the skin-sample offset from code constants while the plan bound frozen v10: this module makes that
situation a FAIL instead of a silent PASS.
"""
from __future__ import annotations


class FrozenParameterMissing(KeyError):
    pass


class Tracked(dict):
    """dict that records which keys were consumed and which were requested with a code default."""

    def __init__(self, label, *a, **k):
        super().__init__(*a, **k)
        self.label = label
        self.consumed = set()
        self.defaulted = set()

    def __getitem__(self, k):
        if not dict.__contains__(self, k):
            raise FrozenParameterMissing("%s: %r is not in the frozen contract (an output-affecting value must not come from code)" % (self.label, k))
        self.consumed.add(k)
        return dict.__getitem__(self, k)

    def get(self, k, default=None):
        if dict.__contains__(self, k):
            self.consumed.add(k)
            return dict.__getitem__(self, k)
        self.defaulted.add(k)
        return default

    def reset_tracking(self):
        self.consumed.clear()
        self.defaulted.clear()


# ---- the explicit registry of output-affecting parameter names (author_rules.<name> / thresholds.<name> of the frozen contract)
OUTPUT_AFFECTING_RULES = (
    # geometry / closure / socket (v6-v10)
    "eyeball_to_aperture_width", "apex_depth_min_mm", "lid_clearance_target_mm", "lid_clearance_bound_mm", "socket_gap_mm", "collar_rings", "collar_conform_profile",
    "collar_relax_iterations", "collar_relax_weight", "collar_start_tangent", "collar_end_tangent", "socket_extra_angle_deg", "lower_lid_fraction", "transition_ring_mm",
    "lower_ring_mm", "eyebrow_clear_mm", "band_snap_mm", "blink_fractions", "look_limits_deg", "sphere_subdivisions", "seam_smoothing_mm", "seam_radial_smoothing_mm",
    "seam_arch_fraction", "margin_conform_mm", "margin_smoothing_mm", "back_shell_spacing_mm", "closure_grid_mm", "field_band_stiffness", "margin_kernel_width",
    "panel_fill_erosion_px", "rim_zone_mm", "rim_search_step_mm", "rim_search_max_mm", "fidelity_erosion_px", "eye_method", "eyeball_texture_px", "socket_interior_srgb",
    "collar_weight_by_arclength", "collar_diagonals", "lid_lid_bin_mm",
    # authored aperture (v11)
    "aperture_round_fraction", "aperture_ring_mm", "aperture_max_move_mm", "aperture_max_iterations", "aperture_taubin_lambda", "aperture_taubin_mu",
    "aperture_taubin_iterations", "aperture_tip_exclusion_mm", "aperture_tip_ramp_mm", "aperture_tip_flow_rate", "aperture_tip_flow_radius_mm",
    "repair_relax_weight", "repair_min_normal_dot", "repair_max_rounds", "aperture_graph_sigma_upper_mm", "aperture_graph_sigma_lower_mm", "aperture_graph_tip_mm", "aperture_lowpass_sigma_mm", "aperture_lowpass_tip_mm", "aperture_lowpass_passes", "canthus_window_mm",
    # clean lid paint (v11)
    "lid_zone_mm", "lid_feather_mm", "liner_upper_mm", "liner_upper_ramp_mm", "liner_lower_mm", "liner_lower_ramp_mm", "liner_rgb", "liner_taper_power", "skin_sample_from_mm",
    "skin_sample_to_mm", "skin_sample_min_channel", "skin_fallback_rgb", "skin_min_ring_pixels", "lid_densify_mm", "lid_window_margin_mm",
    # procedural eyeball (v11)
    "iris_pupil_edge_mm", "iris_limbus_edge_mm", "texture_min_edge_px", "iris_angular_floor", "sclera_shade_iris_factor", "limbal_strength", "limbal_inner_fraction", "iris_noise_amplitude", "iris_angular_amplitude", "iris_noise_cell_px",
    "iris_noise_sigma", "iris_angular_bins", "iris_angular_sigma", "texture_seed", "sclera_shade_strength", "sclera_shade_start_rad", "sclera_shade_end_rad",
    "sclera_shade_factor", "sclera_min_channel", "sclera_min_pixels", "sclera_fallback_rgb", "sclera_shade_fallback_rgb", "limbal_rgb", "pupil_rgb", "palette_percentile",
    "pupil_ratio_floor", "pupil_ratio_ceiling", "pupil_ratio_cap",
    # iris / pupil design from the source (v11)
    "design_blue_margin", "design_blue_min", "design_dark_max", "design_ransac_iterations", "design_inlier_px", "design_min_inlier_fraction", "design_radius_px_min",
    "design_radius_px_max", "design_boundary_erosion_px", "design_dark_dilate_px", "design_min_boundary_points", "design_grid", "design_search_step_mm",
    "design_search_extent_mm", "design_pupil_ratio_min", "design_pupil_ratio_max", "design_pupil_ratio_step", "design_match_radius_range_mm", "design_match_iterations",
    "design_pupil_dark_reach", "design_near_dark_max", "design_seed",
)
OUTPUT_AFFECTING_THRESHOLDS = (
    "lid_clearance_bound_mm", "seam_gap_mm", "seam_corrugation", "lid_lid_slack_mm", "area_ratio_min", "area_ratio_max", "normal_dot_min", "min_neutral_area_mm2",
    "void_pixels_max", "fidelity_p99_delta_e", "fidelity_median_delta_e", "band_membership_min", "texture_unchanged_delta_e", "closed_eye_visible_pixels_max",
    "closed_rim_bad_pixels_max", "seam_min_step_mm", "seam_backstep_mm",
    # local visual checks (v11)
    "local_tip_exclude_mm", "local_dark_max", "local_sample_mm", "lower_rim_offsets_mm", "lower_rim_window_mm", "halo_skin_min_channel", "canthus_window_mm", "grey_chroma_max", "grey_open_px", "grey_lum_min", "grey_lum_max", "turn_step_mm", "halo_from_mm", "halo_to_mm", "halo_base_from_mm",
    "halo_base_to_mm", "liner_min_mm", "liner_max_mm", "liner_range_mm", "liner_centreline_rms_mm", "liner_centreline_max_mm", "liner_iris_overlap_max",
    "canthus_grey_pixels_max", "canthus_turn_deg_max", "lower_rim_jump_max", "lower_rim_deviation_max", "halo_p99_de_max", "pupil_edge_max_mm", "limbus_edge_max_mm",
    "iris_width_error_max", "seam_thickness_median_max_mm", "seam_thickness_max_mm", "seam_ratio_max", "seam_centreline_rms_max_mm", "seam_colour_std_max",
    "seam_skin_fraction_min",
)


# ---- v12: the SOURCE-MATCHED registry.  The v11 thin-liner rules / thresholds that the source band replaces are not part of it.
V12_NEW_RULES = ("lid_method", "source_target_sha256", "band_dark_max", "band_reach_mm", "band_touch_mm", "band_keep_mm", "band_fade_mm", "band_rim_sample_mm", "band_midline_fade_mm",
                 "margin_inner_mm", "iris_vertical_gradient")
V12_DROPPED_RULES = ("liner_upper_mm", "liner_upper_ramp_mm", "liner_lower_mm", "liner_lower_ramp_mm", "liner_taper_power", "lid_densify_mm")
V12_DROPPED_THRESHOLDS = ("liner_min_mm", "liner_max_mm", "liner_range_mm", "liner_centreline_rms_mm", "liner_centreline_max_mm", "liner_iris_overlap_max", "canthus_turn_deg_max",
                          "halo_from_mm", "halo_to_mm", "halo_base_from_mm", "halo_base_to_mm", "halo_p99_de_max", "halo_skin_min_channel", "seam_thickness_median_max_mm",
                          "seam_thickness_max_mm", "seam_ratio_max", "seam_centreline_rms_max_mm", "seam_colour_std_max", "seam_skin_fraction_min")
OUTPUT_AFFECTING_RULES_V12 = tuple(n for n in OUTPUT_AFFECTING_RULES if n not in V12_DROPPED_RULES) + V12_NEW_RULES
OUTPUT_AFFECTING_THRESHOLDS_V12 = tuple(n for n in OUTPUT_AFFECTING_THRESHOLDS if n not in V12_DROPPED_THRESHOLDS)


def registry_for(frozen):
    """(rules registry, thresholds registry) of a frozen contract version: v12 and later use the source-matched registry."""
    ver = str((frozen or {}).get("version", ""))
    if ver.endswith("/12") or ver.endswith("/13"):
        return OUTPUT_AFFECTING_RULES_V12, OUTPUT_AFFECTING_THRESHOLDS_V12
    return OUTPUT_AFFECTING_RULES, OUTPUT_AFFECTING_THRESHOLDS


def coverage_problems(frozen, rules, thresholds, registry_rules=None, registry_thresholds=None):
    if registry_rules is None or registry_thresholds is None:
        rr, rt = registry_for(frozen)
        registry_rules = rr if registry_rules is None else registry_rules
        registry_thresholds = rt if registry_thresholds is None else registry_thresholds
    return _coverage_problems(frozen, rules, thresholds, registry_rules, registry_thresholds)


def _coverage_problems(frozen, rules, thresholds, registry_rules, registry_thresholds):
    """Closed check of the frozen contract against the live stores.  Returns a list of problems (empty = every output-affecting parameter comes from the frozen contract)."""
    fr_rules = set((frozen or {}).get("author_rules", {}))
    fr_thr = set((frozen or {}).get("thresholds", {}))
    out = []
    for n in registry_rules:
        if n not in fr_rules:
            out.append("output-affecting rule %r is not in the frozen contract (author_rules)" % n)
    for n in registry_thresholds:
        if n not in fr_thr:
            out.append("output-affecting threshold %r is not in the frozen contract (thresholds)" % n)
    for n in sorted(set(dict.keys(rules)) - fr_rules):
        out.append("live rule %r holds a value that the frozen contract does not carry (code default)" % n)
    for n in sorted(set(dict.keys(thresholds)) - fr_thr):
        out.append("live threshold %r holds a value that the frozen contract does not carry (code default)" % n)
    for store, tag in ((rules, "rule"), (thresholds, "threshold")):
        for n in sorted(getattr(store, "defaulted", ())):
            out.append("%s %r was read with a code default instead of the frozen contract" % (tag, n))
    return out


def consumed_table(frozen, rules, thresholds):
    """Every consumed output-affecting parameter with its value and its frozen source (key path in the frozen contract)."""
    rows = []
    for store, section, tag in ((rules, "author_rules", "rule"), (thresholds, "thresholds", "threshold")):
        for k in sorted(getattr(store, "consumed", ())):
            fr = (frozen or {}).get(section, {})
            live = dict.__getitem__(store, k) if dict.__contains__(store, k) else None
            rows.append(dict(name=k, kind=tag, value=live, frozen_source=("%s.%s" % (section, k)) if k in fr else None,
                             matches_frozen=bool(k in fr and _same(fr[k], live))))
    return rows


def _same(a, b):
    a = list(a) if isinstance(a, (list, tuple)) else a
    b = list(b) if isinstance(b, (list, tuple)) else b
    return a == b
