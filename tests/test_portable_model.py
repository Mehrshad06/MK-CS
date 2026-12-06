import pytest

from weldlab.inference import resolve_checkpoint
from weldlab.io import sha256_file


def test_cloned_project_uses_bundled_weights_not_historical_absolute_path(tmp_path):
    bundle = tmp_path / "models/trained/session_smaw/best.pt"
    bundle.parent.mkdir(parents=True)
    bundle.write_bytes(b"weights")
    metadata = {
        "best": "C:/nonexistent/old/project/best.pt",
        "best_sha256": sha256_file(bundle),
    }
    assert resolve_checkpoint(tmp_path, "smaw", "session", metadata) == bundle
    bundle.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        resolve_checkpoint(tmp_path, "smaw", "session", metadata)
