"""Defaults of the single large-fleet causal run."""
from scripts.run_causal import parser


def test_default_data_quality_slice_fits_in_memory():
    a = parser().parse_args([])
    assert (a.etl_machines, a.etl_days) == (20, 15)


def test_complete_sequences_drops_every_sequence_with_a_missing_value():
    import numpy as np
    import pandas as pd
    from scripts.run_causal import complete_sequences
    p = pd.DataFrame({"seq": [1, 1, 2, 2, 3, 4], "gm": [1.0, np.nan, 2.0, 3.0, np.inf, 4.0],
                      "other": [0.0, 0.0, 0.0, 0.0, 0.0, np.nan]})
    assert complete_sequences(p, ["gm"]).seq.tolist() == [2, 2, 4]


def test_slice_crops_lists_each_crop_once():
    import pandas as pd
    from scripts.run_causal import slice_crops
    s = pd.DataFrame({"crop": pd.Categorical(["corn", "corn", "corn"], categories=["soy", "corn"])})
    assert slice_crops(s) == ["corn"]
    assert slice_crops(pd.DataFrame({"crop": ["soy", "corn", "soy"]})) == ["corn", "soy"]
