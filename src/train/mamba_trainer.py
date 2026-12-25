from pathlib import Path
from tempfile import NamedTemporaryFile

from src.train.trainer import Trainer


class MambaTrainer(Trainer):
    """Train on one device and save the latest completed epoch for resume."""

    def train(self, start_epoch: int = 0) -> None:
        self.model.train()
        for epoch in range(start_epoch + 1, self.kwargs["epoch"] + 1):
            train_loss = self._train_step(epoch)
            print(f"Training loss after epoch {epoch}: {train_loss:.4f}")
            self._save_checkpoint(epoch)

    def _save_checkpoint(self, epoch: int) -> None:
        checkpoint = Path(self.model_save_path)
        with NamedTemporaryFile(dir=checkpoint.parent, delete=False) as temporary_file:
            temporary_path = Path(temporary_file.name)

        try:
            # Keep the previous checkpoint available until the new one is fully written.
            self.model.save_ckpt(epoch, str(temporary_path), self.optimizer)
            temporary_path.replace(checkpoint)
        finally:
            temporary_path.unlink(missing_ok=True)
