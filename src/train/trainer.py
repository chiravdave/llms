from typing import Any, Dict
from os import path

import torch
from torch.nn import functional as F
from torch.nn import utils
from torch.utils.data import DataLoader
from tqdm import tqdm


class Trainer:
	def __init__(self, model, tokenizer, optimizer, train_dataloader: DataLoader, **kwargs: Dict[str, Any]):
		self.model = model
		self.tokenizer = tokenizer
		self.optimizer = optimizer
		self.train_dataloader = train_dataloader
		self.model_save_path = path.join(kwargs['model_save_dir'], kwargs['ckpt'])
		self.kwargs = kwargs

	def train(self):
		epoch, min_loss = self.kwargs['epoch'], float("inf")
		for e in range(1, epoch + 1):
			train_loss = self._train_step(e)
			print(f"Train Loss after {e} epoch: {train_loss}")
			if min_loss > train_loss:
				min_loss = train_loss
				self.model.save_ckpt(e, self.model_save_path, self.optimizer)

	def train_ddp(self):
		epoch, min_loss = self.kwargs['epoch'], float("inf")
		is_main_rank = torch.distributed.get_rank() == 0
		for e in range(1, epoch + 1):
			self.train_dataloader.sampler.set_epoch(e)
			train_loss = self._train_step(e, show_progress=is_main_rank, distributed=True)
			if is_main_rank:
				print(f"Train Loss after {e} epoch: {train_loss}")
				if min_loss > train_loss:
					min_loss = train_loss
					self.model.module.save_ckpt(e, self.model_save_path, self.optimizer)

	def _train_step(
		self, epoch: int, *, show_progress: bool = True, distributed: bool = False
	) -> float:
		device = self.kwargs.get('device')
		device_type = self.kwargs.get('device_type')
		use_mix_precision = self.kwargs.get('use_mix_precision', True)
		gradient_clip = self.kwargs.get('gradient_clip', 1.0)
		pad_token_id = self.tokenizer.pad_token_id
		loss_sum = 0.0
		token_count = 0
		with tqdm(
			self.train_dataloader,
			desc=f"Epoch {epoch}/{self.kwargs['epoch']}",
			unit="batch",
			dynamic_ncols=True,
			disable=not show_progress,
		) as batches:
			for input_token_ids, target_token_ids in batches:
				batch_token_count = target_token_ids.ne(pad_token_id).sum().item()
				loss_divisor = max(batch_token_count, 1)
				input_token_ids, target_token_ids = input_token_ids.to(device), target_token_ids.to(device)
				self.optimizer.zero_grad()
				with torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=use_mix_precision):
					predictions = self.model(input_token_ids)
					batch_loss_sum = F.cross_entropy(
						predictions.view(-1, predictions.shape[-1]), target_token_ids.view(-1),
						ignore_index=pad_token_id, reduction="sum",
					)
					# Backpropagate the usual mean loss over this batch's real targets.
					loss = batch_loss_sum / loss_divisor
				loss.backward()
				utils.clip_grad_norm_(self.model.parameters(), max_norm=gradient_clip)
				self.optimizer.step()
				batch_loss_total = batch_loss_sum.item()
				loss_sum += batch_loss_total
				token_count += batch_token_count
				if show_progress:
					batch_loss = batch_loss_total / loss_divisor
					batches.set_postfix(batch_loss=f"{batch_loss:.4f}", refresh=False)

		if distributed:
			# Every rank contributes before rank zero logs loss or saves a checkpoint.
			totals = torch.tensor([loss_sum, token_count], dtype=torch.float64, device=device)
			torch.distributed.all_reduce(totals, op=torch.distributed.ReduceOp.SUM)
			loss_sum, token_count = totals.tolist()
		if token_count == 0:
			raise ValueError("Training produced no non-padding targets")
		return loss_sum / token_count
