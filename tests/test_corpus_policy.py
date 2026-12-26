import json
import pytest
from shadow.datasets.policy import evaluation_only
from shadow.training.data import translation_records


@pytest.mark.parametrize("source", ["ntrex128-zh-km", "FLORES-200", "flores_plus", "NTREX", "fleurs-cmn-smoke"])
def test_benchmark_cannot_leak_into_training(tmp_path, source):
    assert evaluation_only(source)
    row = json.dumps({"zh": "你好", "km": "សួស្តី", "source": source})
    for split in ("train", "validation", "test"):
        file = tmp_path / f"{split}.jsonl"
        file.write_text(row)
        if split == "test":
            assert translation_records(file)[0]["source"] == source
        else:
            with pytest.raises(ValueError, match="evaluation-only"):
                translation_records(file)
    assert not evaluation_only("alt-100")
