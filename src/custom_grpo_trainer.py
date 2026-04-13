#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
custom_grpo_trainer.py - GRPO trainer with dense PIR rewards and alignment loss.
"""

import json
import os
import time
from typing import Any, Dict, List, Optional

import torch

try:
    from trl import GRPOTrainer
except Exception as exc:  # pragma: no cover - import guard
    raise RuntimeError("trl is required to use CustomGRPOTrainer") from exc

from alignment_utils import compute_alignment_loss, extract_alignment_examples
from pir_reward import lookup_pir_trace
from retrieval import get_tag


def _gather_logps(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logps = torch.log_softmax(logits.float(), dim=-1)
    return torch.gather(logps, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)


class CustomGRPOTrainer(GRPOTrainer):
    """
    GRPO variant that injects token-level PIR rewards and an auxiliary contrastive loss.

    The implementation intentionally stays close to the common GRPO one-step update:
    - advantages remain sample-level coming from the trainer pipeline
    - PIR dense rewards are added as token-level shaping terms
    - an InfoNCE loss is computed from <think> and <information> hidden states
    """

    def __init__(
        self,
        *args,
        alignment_beta: float = 0.05,
        alignment_temperature: float = 0.1,
        token_reward_scale: float = 1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.alignment_beta = float(alignment_beta)
        self.alignment_temperature = float(alignment_temperature)
        self.token_reward_scale = float(token_reward_scale)
        self.latest_alignment_examples = []
        self.debug_log_completions = False
        self.debug_log_max_samples = 2
        self.debug_log_path = None

    def _build_dense_reward_tensor(self, prompt_texts: List[str], completion_texts: List[str], completion_mask: torch.Tensor) -> torch.Tensor:
        dense = torch.zeros(
            completion_mask.size(0),
            completion_mask.size(1),
            dtype=torch.float32,
            device=completion_mask.device,
        )
        for i, (prompt_text, completion_text) in enumerate(zip(prompt_texts, completion_texts)):
            trace = lookup_pir_trace(prompt_text, completion_text)
            if trace is None or not trace.dense_rewards:
                continue
            width = min(len(trace.dense_rewards), dense.size(1))
            dense[i, :width] = torch.tensor(trace.dense_rewards[:width], dtype=torch.float32, device=dense.device)
        return dense * completion_mask.float()

    def _decode_batch_text(self, tokenizer, ids: torch.Tensor, mask: torch.Tensor) -> List[str]:
        texts = []
        for row_ids, row_mask in zip(ids, mask):
            valid_ids = row_ids[row_mask.bool()].tolist()
            texts.append(tokenizer.decode(valid_ids, skip_special_tokens=True) if valid_ids else "")
        return texts

    def _append_jsonl(self, path: str, obj: Dict[str, Any]):
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def _log_debug_samples(self, prompt_texts: List[str], completion_texts: List[str], dense_rewards: torch.Tensor):
        if not self.debug_log_completions or not self.debug_log_path:
            return
        limit = min(len(completion_texts), int(self.debug_log_max_samples))
        for i in range(limit):
            completion = completion_texts[i]
            prompt = prompt_texts[i]
            trace = lookup_pir_trace(prompt, completion)
            self._append_jsonl(self.debug_log_path, {
                "ts": time.time(),
                "sample_idx": i,
                "prompt": prompt,
                "completion": completion,
                "think": get_tag(completion, "think"),
                "search": get_tag(completion, "search"),
                "answer": get_tag(completion, "answer"),
                "has_information_tag": bool(get_tag(completion, "info")),
                "dense_reward_sum": float(dense_rewards[i].sum().detach().cpu()),
                "dense_reward_nonzero": int((dense_rewards[i].abs() > 1e-8).sum().detach().cpu()),
                "dominant_label": (trace.dominant_label if trace is not None else "missing"),
                "answer_token_span": (trace.answer_token_span if trace is not None else None),
                "search_token_spans": (trace.search_token_spans if trace is not None else []),
            })

    def _compute_policy_loss(self, model, inputs: Dict[str, Any]) -> torch.Tensor:
        prompt_ids = inputs["prompt_ids"]
        prompt_mask = inputs["prompt_mask"]
        completion_ids = inputs["completion_ids"]
        completion_mask = inputs["completion_mask"].float()
        advantages = inputs["advantages"].float()

        input_ids = torch.cat([prompt_ids, completion_ids], dim=1)
        attention_mask = torch.cat([prompt_mask, completion_mask.long()], dim=1)

        model_kwargs = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "use_cache": False,
            "output_hidden_states": bool(self.alignment_beta > 0.0),
        }
        if "pixel_values" in inputs:
            model_kwargs["pixel_values"] = inputs["pixel_values"]
        if "image_grid_thw" in inputs:
            model_kwargs["image_grid_thw"] = inputs["image_grid_thw"]

        outputs = model(**model_kwargs)
        logits_to_keep = completion_ids.size(1)
        logits = outputs.logits[:, -(logits_to_keep + 1):-1, :]
        per_token_logps = _gather_logps(logits, completion_ids)

        old_per_token_logps = inputs.get("old_per_token_logps")
        if old_per_token_logps is None:
            old_per_token_logps = per_token_logps.detach()
        ratio = torch.exp(per_token_logps - old_per_token_logps)

        epsilon = float(getattr(self.args, "epsilon", 0.2))
        clipped_ratio = torch.clamp(ratio, 1.0 - epsilon, 1.0 + epsilon)

        tokenizer = getattr(self, "processing_class", None)
        prompt_texts = self._decode_batch_text(tokenizer, prompt_ids, prompt_mask) if tokenizer is not None else [""] * prompt_ids.size(0)
        completion_texts = self._decode_batch_text(tokenizer, completion_ids, completion_mask.long()) if tokenizer is not None else [""] * completion_ids.size(0)
        dense_rewards = self._build_dense_reward_tensor(prompt_texts, completion_texts, completion_mask)
        self._log_debug_samples(prompt_texts, completion_texts, dense_rewards)
        token_advantages = advantages.unsqueeze(1) + (self.token_reward_scale * dense_rewards)

        surrogate_a = ratio * token_advantages
        surrogate_b = clipped_ratio * token_advantages
        policy_term = torch.minimum(surrogate_a, surrogate_b)

        ref_per_token_logps = inputs.get("ref_per_token_logps")
        if ref_per_token_logps is not None:
            kl = torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1.0
        else:
            kl = torch.zeros_like(policy_term)

        beta = float(getattr(self, "beta", getattr(self.args, "beta", 0.0)))
        token_loss = -(policy_term - beta * kl)
        base_loss = ((token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1).clamp_min(1.0)).mean()

        alignment_loss = torch.tensor(0.0, device=base_loss.device)
        if self.alignment_beta > 0.0 and tokenizer is not None and getattr(outputs, "hidden_states", None):
            labels = []
            for prompt_text, completion_text in zip(prompt_texts, completion_texts):
                trace = lookup_pir_trace(prompt_text, completion_text)
                labels.append(trace.dominant_label if trace is not None else "unknown")
            examples = extract_alignment_examples(
                tokenizer=tokenizer,
                last_hidden_state=outputs.hidden_states[-1],
                prompt_ids=prompt_ids,
                prompt_mask=prompt_mask,
                completion_ids=completion_ids,
                completion_mask=completion_mask.long(),
                labels=labels,
            )
            self.latest_alignment_examples = examples
            alignment_loss = compute_alignment_loss(examples, temperature=self.alignment_temperature).to(base_loss.device)

        total_loss = base_loss + (self.alignment_beta * alignment_loss)

        metrics = getattr(self, "_metrics", None)
        if isinstance(metrics, dict):
            metrics.setdefault("loss/base_grpo", []).append(float(base_loss.detach().cpu()))
            metrics.setdefault("loss/alignment", []).append(float(alignment_loss.detach().cpu()))
            metrics.setdefault("reward/dense_mean", []).append(float(dense_rewards.mean().detach().cpu()))

        return total_loss

    def compute_loss(self, model, inputs, return_outputs: bool = False, num_items_in_batch: Optional[int] = None):
        if return_outputs:
            raise ValueError("CustomGRPOTrainer.compute_loss does not return model outputs")
        try:
            return self._compute_policy_loss(model, inputs)
        except torch.OutOfMemoryError:
            raise
        except Exception:
            try:
                return super().compute_loss(model, inputs, return_outputs=return_outputs, num_items_in_batch=num_items_in_batch)
            except TypeError:
                return super().compute_loss(model, inputs, return_outputs=return_outputs)
