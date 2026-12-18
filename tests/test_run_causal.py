"""Defaults of the single large-fleet causal run."""
from scripts.run_causal import parser


def test_default_data_quality_slice_fits_in_memory():
    a = parser().parse_args([])
    assert (a.etl_machines, a.etl_days) == (20, 15)
