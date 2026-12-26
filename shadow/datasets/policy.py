"""Guard publisher test corpora even if imported under a different working dataset name."""
import re


def evaluation_only(source: str) -> bool:
    return bool(re.match(r"^(?:ntrex(?:128)?|flores(?:200|plus)?|fleurs-(?:cmn|km)-smoke)(?:$|[-_+./])",
                         (source or "").strip().lower()))


def check_training_source(source: str) -> None:
    if evaluation_only(source):
        raise ValueError(f"{source} is evaluation-only. Use a test-only split (0, 0, 1) and train on separate data.")
