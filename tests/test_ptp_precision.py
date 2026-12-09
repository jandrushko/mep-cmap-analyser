"""Peak-to-peak is measured at full precision and rounded only for the file.

It was rounded to two decimals in the trial rows, and the EMG compensation
(a quantile regression, where rounding creates ties), the normalisation,
detrending and summaries were all computed from those rows. On one study the
compensation slope moved by a median 2.9 % from the rounding alone.
"""
import inspect

from mep_cmap import pipeline


def test_the_rows_carry_the_exact_value():
    src = inspect.getsource(pipeline.pipeline_quantify_segments)
    assert "auto_row  [_C_PTP] = float(auto_ptp)" in src
    assert "manual_row[_C_PTP] = float(man_ptp)" in src
    assert "round(auto_ptp" not in src and "round(man_ptp" not in src


def test_the_file_is_rounded_to_a_microvolt_on_a_copy():
    src = inspect.getsource(pipeline.pipeline_write_outputs)
    assert '.round(3)' in src and "out = df.copy()" in src
    assert '_tag_channel(_for_file(df_all)).to_csv(_p("trials.csv")' in src
    assert '_for_file(df_all)[_cols].to_csv(_p("trials_selected.csv")' in src
