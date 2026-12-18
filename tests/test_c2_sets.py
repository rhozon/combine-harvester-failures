"""Which adjustment set moves the causal-graph estimate: the shipped set, the graph's own set, hidden state."""
from scripts.c2_sets import variants


def test_variants_add_to_the_shipped_set_without_repeats():
    v = variants(["rain_fc", "hour", "gm"])
    assert list(v) == ["shipped", "auto_feed", "graph", "graph_crop_state", "graph_operator", "graph_all_hidden"]
    assert v["shipped"] == ["rain_fc", "hour", "gm"]
    assert v["auto_feed"] == ["rain_fc", "hour", "gm", "auto_feed"]
    assert v["graph"] == ["rain_fc", "hour", "gm", "auto_feed", "dealer_km", "rain_mm", "yield_n"]
    assert v["graph_crop_state"][-2:] == ["straw_moisture", "green_stem"]
    assert v["graph_operator"][-2:] == ["skill", "management"]
    assert len(v["graph_all_hidden"]) == len(set(v["graph_all_hidden"])) == 11
