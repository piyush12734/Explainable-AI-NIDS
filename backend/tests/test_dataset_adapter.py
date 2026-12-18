import pandas as pd
import pytest
from services.dataset_adapter import adapt_dataframe
from services.model_service import model_service


def _features():
    model_service._ensure_loaded()
    return model_service.feature_names


def test_exact_cicids_features_keep_model_order():
    names = _features()
    source = pd.DataFrame([{name: 1 for name in names}])
    result = adapt_dataframe(source, names)
    assert result.compatible
    assert list(result.dataframe.columns) == names
    assert result.dataset_type == "cicids2017_or_cicflowmeter"


def test_known_cicflowmeter_aliases_are_mapped():
    names = _features()
    rename = {
        "Destination Port": "Dst Port",
        "Total Fwd Packets": "Tot Fwd Pkts",
        "Total Backward Packets": "Tot Bwd Pkts",
        "Flow Bytes/s": "Flow Byts/s",
        "Flow Packets/s": "Flow Pkts/s",
    }
    source = pd.DataFrame([{rename.get(name, name): 1 for name in names}])
    result = adapt_dataframe(source, names)
    assert result.compatible
    assert list(result.dataframe.columns) == names
    assert result.dataframe.iloc[0]["Destination Port"] == 1


def test_generic_manual_mapping():
    names = _features()
    source = pd.DataFrame({"dst_port_custom": [443], **{name: [1] for name in names if name != "Destination Port"}})
    result = adapt_dataframe(source, names, {"dst_port_custom": "Destination Port"})
    assert result.compatible
    assert result.dataframe.iloc[0]["Destination Port"] == 443


def test_unsw_nb15_is_not_falsely_converted():
    names = _features()
    source = pd.DataFrame({"srcip": ["1.1.1.1"], "sport": [1234], "dstip": ["2.2.2.2"], "dsport": [80], "sttl": [64], "dttl": [60]})
    result = adapt_dataframe(source, names)
    assert result.dataset_type == "unsw_nb15"
    assert not result.compatible
    assert len(result.missing_features) > 0


def test_duplicate_manual_target_rejected():
    names = _features()
    source = pd.DataFrame({"a": [1], "b": [2]})
    with pytest.raises(ValueError, match="same model feature"):
        adapt_dataframe(source, names, {"a": "Destination Port", "b": "Destination Port"})
