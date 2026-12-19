import json

import pytest

from scripts.page_numbers import blocks, collected, fill, numbers, render


def test_fill_formats_numbers_per_language():
    nums = {"bias": -0.2168, "share": 0.534, "n": 400}
    t = "bias {bias:.2f}, share {share:%0}, fleet {n:,d}"
    assert fill(t, nums, "en") == "bias -0.22, share 53%, fleet 400"
    assert fill(t, {**nums, "n": 4000}, "pt") == "bias -0,22, share 53%, fleet 4.000"
    assert fill("{bias:+.1f}", nums, "pt") == "-0,2"


def test_fill_spells_small_counts_in_words():
    assert fill("{n:w} power classes", {"n": 4}, "en") == "four power classes"
    assert fill("{n:wf} classes", {"n": 4}, "pt") == "quatro classes"
    assert fill("{n:wf} classes, {n:w} grupos", {"n": 2}, "pt") == "duas classes, dois grupos"
    assert fill("{n:w}", {"n": 1.0}, "en") == "one"
    assert fill("{n:w} classes", {"n": 13}, "en") == "13 classes"      # past ten, digits


def test_fill_refuses_a_number_that_is_not_in_the_results():
    with pytest.raises(KeyError, match="missing"):
        fill("{missing:.2f}", {"bias": 1.0}, "en")


def test_fill_leaves_css_and_js_braces_alone():
    t = "<style>.a { color: red; }</style> {x:.1f} {{literal}}"
    assert fill(t, {"x": 1.25}, "en") == "<style>.a { color: red; }</style> 1.2 {literal}"


def _put(root, rel, obj):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj) if not isinstance(obj, str) else obj, encoding="utf-8")


@pytest.fixture
def tree(tmp_path):
    _put(tmp_path, "configs/world.yaml", "base:\n  seasons: ['2022/23', '2023/24', '2024/25']\n")
    _put(tmp_path, "results/truth/world-v1/manifest.json",
         {"args": {"machines": 400}, "seconds": {"e1_a": 3600.0, "e2_a": 1800.0}, "complete": True})
    _put(tmp_path, "results/truth/world-v1/e2_a.json", [
        {"contrast": "throughput_0.9_vs_0.7", "outcome": "plugs_per_100h", "value": 2.03, "mcse": 0.02},
        {"contrast": "review_full_vs_partial", "outcome": "downtime_per_100h", "value": -0.39, "mcse": 0.05}])
    _put(tmp_path, "results/truth/world-v1/e4_a.json",
         {"value": {"ha_equiv": 4443.8}, "constant_values": {"push": 4382.9, "steady": 3657.2, "careful": 3241.4},
          "mcse": 2.7})
    return tmp_path


def test_numbers_reads_truth_by_short_contrast_names(tree):
    n = numbers(tree)
    assert n["n_machines"] == 400 and n["n_seasons"] == 3
    assert n["truth_thr"] == 2.03 and n["e2_thr_plugs_per_100h"] == 2.03
    assert n["e2_review_downtime_per_100h"] == -0.39
    assert n["oracle_ha"] == 4443.8 and n["const_push_ha"] == 4382.9
    assert n["truth_hours"] == pytest.approx(1.5)


def test_numbers_reads_prediction_and_causal(tree):
    _put(tree, "results/prediction/world-v1_a.json", {
        "train": {"machines": 280, "seasons": ["2022/23", "2023/24"]},
        "test": {"machines": 120, "windows": 330276, "plugs": 1595},
        "P1": {"logit": {"scores": {"auc_30min": 0.61, "calibration_slope_30min": 0.84}, "frailty_sd": 0.11}},
        "P3": {"scores": {"auc_30min": 0.606, "calibration_slope_30min": 0.75}},
        "alarms": {"P1_logit": {"events_warned_10min": 0.165, "median_lead_min": 50.0,
                                "false_alarms_per_day": 0.99}},
        "pairs_on_truth_scale": [{}] * 45,
        "interaction_recovery": {"true": [{}] * 17,
                                 "P1_reri": {"found": ["x"] * 9, "precision": 1.0, "recall": 0.53},
                                 "P3_shap_top10_unsigned": {"found": ["y"] * 10, "precision": 0.0, "recall": 0.0},
                                 "P1_ai_norton_lagged": {"found": [], "precision": None, "recall": 0.0}},
        "seconds": {"p1": 600.0, "p3": 300.0}})
    _put(tree, "results/causal/world-v1_a.json", {
        "C2": {"value": 1.56, "se": 0.058, "ci": [1.44, 1.67], "truth": 2.03, "bias": -0.47, "covers": False},
        "C4": {"truncated": {"value": 1.05, "ci": [0.6, 1.5], "bias": -0.98,
                             "note": "C4 MSM-IPW, ESS=49737 of 3245875, 89.1 effective machines, weights truncated"},
               "untruncated": {"value": 0.12, "ci": None, "bias": -1.9,
                               "note": "C4 MSM-IPW, ESS=5 of 3245875, 1.0 effective machines: no interval"}},
        "C7": {"pehe_per_100h": 0.287},
        "C9": {"valid_2sls": {"value": -0.62, "ci": [-1.9, 0.6]}, "invalid_2sls": {"value": 2.44, "ci": [-9, 14]}},
        "sensitivity": {"e_value": 2.37, "robustness_value": 0.71},
        "policy": {"value": {"ha_equiv": 3891.2}, "regret_ha_equiv": 552.5, "oracle_value_ha_equiv": 4443.8},
        "seconds": {"C1": 60.0, "C5": 1200.0}})
    n = numbers(tree)
    assert n["p1_auc30"] == 0.61 and n["p3_calib"] == 0.75 and n["p1_warned"] == 0.165
    assert n["n_pairs"] == 45 and n["n_true_pairs"] == 17
    assert n["p_train_machines"] == 280 and n["p_train_seasons"] == 2 and n["p_test_machines"] == 120
    assert n["rec_reri_tp"] == 9 and n["rec_shap_tp"] == 0 and n["rec_ainorton_tp"] == 0
    assert n["pred_minutes"] == pytest.approx(15.0)
    assert n["c2_value"] == 1.56 and n["c2_lo"] == 1.44 and n["c2_hi"] == 1.67
    assert n["c4_value"] == 1.05 and n["c4_ess_machines"] == pytest.approx(89.1)
    assert n["c4u_value"] == 0.12 and "c4u_lo" not in n and n["c4u_ess_machines"] == 1.0
    assert n["c7_pehe"] == 0.287 and n["c9_invalid_value"] == 2.44
    assert n["sens_evalue"] == 2.37 and n["policy_ha"] == 3891.2 and n["policy_regret"] == 552.5
    assert n["causal_minutes"] == pytest.approx(21.0)


def test_numbers_reads_monte_carlo_rows_and_skips_missing_values(tree):
    _put(tree, "results/mc/world-v1_a_m100.json", {
        "machines": 100, "reps": 50, "heavy_reps": 20, "errors": [{}] * 6,
        "performance": [
            {"method": "C2", "estimand": "throughput", "truth": 2.03, "bias": -0.285, "mcse_bias": 0.026,
             "coverage": 0.32, "mcse_coverage": 0.066, "rmse": 0.33, "width": 0.4, "n": 50},
            {"method": "C4_untruncated", "estimand": "throughput", "truth": 2.03, "bias": -0.48,
             "mcse_bias": 0.65, "coverage": None, "mcse_coverage": None, "rmse": 4.6, "width": None, "n": 50},
            {"method": "C7", "estimand": "cell_soy1_axial1", "truth": 2.12, "bias": 0.22, "mcse_bias": 0.09,
             "coverage": None, "mcse_coverage": None, "rmse": 0.45, "width": None, "n": 20}]})
    n = numbers(tree)
    assert n["mc_a_machines"] == 100 and n["mc_a_errors"] == 6
    assert n["mc_a_c2_bias"] == -0.285 and n["mc_a_c2_cov"] == 0.32 and n["mc_a_c2_mcse_cov"] == 0.066
    assert n["mc_a_c4_untruncated_bias"] == -0.48 and "mc_a_c4_untruncated_cov" not in n
    assert n["mc_a_c7_cell_soy1_axial1_bias"] == 0.22


def test_numbers_reads_monte_carlo_mean_and_spread(tree):
    _put(tree, "results/mc/world-v1_a_m100.json", {
        "machines": 100, "reps": 50, "heavy_reps": 20, "errors": [],
        "performance": [{"method": "C2", "estimand": "throughput", "truth": 2.03, "mean": 1.746, "bias": -0.285,
                         "emp_se": 0.129, "mcse_bias": 0.026, "coverage": 0.32, "mcse_coverage": 0.066,
                         "rmse": 0.313, "width": 0.45, "n": 50}]})
    n = numbers(tree)
    assert n["mc_a_c2_mean"] == 1.746 and n["mc_a_c2_sd"] == 0.129


def test_numbers_reads_the_careful_and_careless_etl_runs(tree):
    _put(tree, "results/causal/world-v1_a.json", {"etl_bias": {
        "careful": {"windows": 51840, "C2": {"value": 1.5, "se": 0.2}, "C4": {"value": 1.1}},
        "careless": {"windows": 53000, "C2": {"value": 1.2, "se": 0.2}, "C4": {"value": None}},
        "careless_minus_careful": {"C2": -0.3, "C4": None},
        "slice": {"machines": 60, "days": 15, "defect_rate": 0.05}}})
    n = numbers(tree)
    assert n["etl_careful_windows"] == 51840 and n["etl_careful_c2"] == 1.5 and n["etl_careless_c2"] == 1.2
    assert n["etl_diff_c2"] == -0.3 and "etl_diff_c4" not in n and "etl_careless_c4" not in n
    assert n["etl_slice_machines"] == 60 and n["etl_slice_defect_rate"] == 0.05


def test_numbers_reads_etl_errors_c2_sets_power_classes_and_shap_within_candidates(tree):
    _put(tree, "configs/world.yaml", "base:\n  seasons: ['2022/23']\n  power_class:\n    share: [0.2, 0.3, 0.3, 0.2]\n"
                                     "  plug:\n    downtime_min: [20.0, 60.0]\n")
    _put(tree, "results/causal/world-v1_a.json", {"etl_bias": {
        "careful": {"C2": {"value": 0.88, "se": 0.53}}, "careless": {"C2": {"value": 0.39, "se": 0.59}}}})
    _put(tree, "results/causal/world-v1_a_c2_sets.json", {"truth": {"value": 2.03, "mcse": 0.02}, "variants": {
        "shipped": {"value": 1.56, "se": 0.06, "ci": [1.44, 1.67]},
        "graph_crop_state": {"value": 1.9, "se": 0.07, "ci": [1.76, 2.04]}}})
    _put(tree, "results/prediction/world-v1_a.json", {"P1": {"logit": {"scores": {}}}, "P3": {"scores": {}},
         "interaction_recovery": {"true": ["a x b x [+]"],
                                  "P3_shap_top10_candidates": {"found": ["a x b", "c x d"], "precision": 0.5,
                                                               "recall": 1.0}}})
    n = numbers(tree)
    assert n["etl_careful_c2_se"] == 0.53 and n["etl_careless_c2_se"] == 0.59
    assert n["c2set_truth"] == 2.03 and n["c2set_shipped_value"] == 1.56
    assert n["c2set_graph_crop_state_lo"] == 1.76 and n["c2set_graph_crop_state_hi"] == 2.04
    assert n["n_power_classes"] == 4 and (n["plug_min_lo"], n["plug_min_hi"]) == (20.0, 60.0)
    assert n["rec_shapc_n"] == 2 and n["rec_shapc_tp"] == 1


def _with_pairs(tree):
    _put(tree, "results/prediction/world-v1_a.json", {
        "P1": {"logit": {"scores": {}}}, "P3": {"scores": {}},
        "interaction_recovery": {"true": ["belt_slip x engine_rpm x [-]", "rotor_pressure x belt_slip x [+]"]}})


def test_blocks_list_the_planted_pairs_in_each_language(tree):
    _with_pairs(tree)
    en, pt = blocks(tree, "en")["planted_pairs"], blocks(tree, "pt")["planted_pairs"]
    assert en.splitlines() == ["- Belt slip and engine speed: less than additive",
                               "- Rotor pressure and belt slip: more than additive"]
    assert pt.splitlines()[1] == "- Pressão do rotor e patinação da correia: mais que aditivo"


def test_render_fills_blocks_and_numbers_and_takes_extra_counts(tree):
    _with_pairs(tree)
    t = "Truth {truth_thr:.2f} with {n_tests:d} tests.\n\n[[planted_pairs]]\n"
    out = render(t, tree, "pt", extra={"n_tests": 120})
    assert out.startswith("Truth 2,03 with 120 tests.")
    assert "- Patinação da correia e rotação do motor: menos que aditivo" in out
    with pytest.raises(KeyError, match="nothing"):
        render("[[nothing]]", tree, "en")


def test_blocks_name_a_planted_trio(tree):
    _put(tree, "results/prediction/world-v1_a.json", {"interaction_recovery": {
        "true": ["throughput_ratio>0.9 x straw_moisture>22 x green_stem>0.2 x [+]"]}})
    assert blocks(tree, "en")["planted_pairs"] == (
        "- Feed above 0.9, straw moisture above 22% and green stem above 0.2: more than additive")
    assert blocks(tree, "pt")["planted_pairs"] == (
        "- Alimentação acima de 0,9, umidade da palha acima de 22% e haste verde acima de 0,2: mais que aditivo")


def test_blocks_say_which_crops_the_data_quality_slice_cut(tree):
    _put(tree, "configs/world.yaml", "base:\n  seasons: ['2022/23']\n  crops:\n    soy: {}\n    corn: {}\n")
    _put(tree, "results/causal/world-v1_a.json", {"etl_bias": {"slice": {"machines": 20, "crops": ["corn"]}}})
    assert blocks(tree, "en")["etl_crops"] == ("The comparison of the careful and careless pipelines applies to corn "
                                               "only; soybeans were outside the cut.")
    assert blocks(tree, "pt")["etl_crops"] == ("A comparação entre o pipeline cuidadoso e o descuidado vale só para o "
                                               "milho; a soja ficou fora do recorte.")
    _put(tree, "results/causal/world-v1_a.json", {"etl_bias": {"slice": {"crops": ["corn", "soy"]}}})
    assert blocks(tree, "en")["etl_crops"] == "The cut covers soybeans and corn."
    assert blocks(tree, "pt")["etl_crops"] == "O recorte cobre a soja e o milho."


def test_main_writes_the_readme_and_both_case_pages(tree, monkeypatch):
    from scripts import page_numbers
    _put(tree, "docs/templates/README.md.tmpl", "R {truth_thr:.2f} {n_tests:d}")
    _put(tree, "docs/templates/page-en.qmd.tmpl", "E {truth_thr:.2f} {n_slow:d}")
    _put(tree, "docs/templates/page-pt.qmd.tmpl", "P {truth_thr:.2f}")
    monkeypatch.setattr(page_numbers, "count_tests", lambda root: {"n_tests": 7, "n_slow": 1})
    site = tree / "site"
    page_numbers.main(["--root", str(tree), "--pages", str(site)])
    assert (tree / "README.md").read_text(encoding="utf-8") == "R 2.03 7"
    assert (site / "portfolio" / "combine-harvester-failures.qmd").read_text(encoding="utf-8") == "E 2.03 1"
    assert (site / "pt" / "portfolio" / "combine-harvester-failures.qmd").read_text(encoding="utf-8") == "P 2,03"


def test_collected_reads_the_pytest_summary_line():
    assert collected("tests/test_a.py::t1\n\n104 tests collected in 3.21s\n") == 104
    assert collected("1 test collected in 0.5s") == 1
    assert collected("3/108 tests collected (105 deselected) in 4.0s") == 3


def test_numbers_reads_the_truth_workers(tree):
    _put(tree, "results/truth/world-v1/manifest.json", {"args": {"machines": 400, "jobs": 3}, "seconds": {"e1_a": 7200}})
    n = numbers(tree)
    assert n["truth_jobs"] == 3 and n["truth_hours"] == 2.0
