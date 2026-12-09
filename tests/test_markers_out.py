"""pipeline_quantify_segments can report the markers each trial was measured with.

The browser's Data Inspector draws these rather than reconstructing them: the
trials file does not say where the peaks or the AUC window fell, and the
reconstruction disagreed with the analysis (AUC start beside a different onset,
offset beside a different silent-period start). The report is optional and
changes nothing measured; outputs were checksummed with and without it.
"""
import inspect

from mep_cmap import pipeline


def test_the_report_is_optional_and_reaches_the_measurement():
    assert inspect.signature(pipeline.pipeline_quantify_segments).parameters["markers_out"].default is None
    assert inspect.signature(pipeline.run_pipeline).parameters["markers_out"].default is None
    assert "markers_out=markers_out" in inspect.getsource(pipeline.run_pipeline)


def test_the_onset_reported_is_the_latency_the_trials_file_carries():
    """Recorded after resolve_reported_latency, so a consensus latency is
    shown where the trials file reports one, not the single method's onset."""
    src = inspect.getsource(pipeline.pipeline_quantify_segments)
    assert src.index("_man_lat_val, _man_lat_src = resolve_reported_latency(") < src.index("markers_out[mk] = {")
    assert '"onset_idx": _ms2i(_man_lat_val)' in src


def test_every_auc_rule_records_its_window():
    src = inspect.getsource(pipeline.pipeline_quantify_segments)
    body = src[src.index("_auc_win = None"):src.index("markers_out[mk] = {")]
    assert body.count("_auc_win = (") == 4, "each of the four AUC rules must say which window it measured"
