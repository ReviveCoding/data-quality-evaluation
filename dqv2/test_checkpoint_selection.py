"""An epoch and the adjacent batch snapshot can both exist after a restart."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from downstream_resumable import _latest_checkpoint


class CheckpointSelectionTest(unittest.TestCase):
    def test_batch_is_current_only_until_epoch_commits(self):
        with tempfile.TemporaryDirectory() as tmp:
            epoch, batch = Path(tmp)/"epoch.pt", Path(tmp)/"batch.pt"
            experiment = SimpleNamespace(checkpoint_spec="condition-a")
            self.assertEqual(_latest_checkpoint(epoch, batch, "cpu", experiment), (None, False))
            torch.save({"loss": [1.0], "experiment": "condition-a"}, batch)
            torch.save({"loss": [1.0], "experiment": "condition-a"}, epoch)
            record, from_batch = _latest_checkpoint(epoch, batch, "cpu", experiment)
            self.assertTrue(from_batch)
            torch.save({"loss": [1.0, 0.5], "experiment": "condition-a"}, epoch)
            record, from_batch = _latest_checkpoint(epoch, batch, "cpu", experiment)
            self.assertFalse(from_batch)
            self.assertEqual(record["loss"], [1.0, 0.5])
            torch.save({"loss": [1.0], "experiment": "condition-b"}, batch)
            with self.assertRaisesRegex(ValueError, "supervision mismatch"):
                _latest_checkpoint(epoch, batch, "cpu", experiment)


if __name__ == "__main__":
    unittest.main()
