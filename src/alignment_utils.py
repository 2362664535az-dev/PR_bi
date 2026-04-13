#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
alignment_utils.py - Hidden-state extraction and contrastive alignment helpers.
"""

import math
import re
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


THINK_CLOSE_RE = re.compile(r"</\s*think\s*>", re.I)
INFO_CLOSE_RE = re.compile(r"</\s*information\s*>", re.I)


@dataclass
class AlignmentExample:
    reasoning_embed: Optional[torch.Tensor]
    evidence_embed: Optional[torch.Tensor]
    reasoning_position: Optional[int]
    evidence_position: Optional[int]
    label: str
    prompt_text: str
    completion_text: str


def decode_masked_sequence(tokenizer, ids: torch.Tensor, mask: torch.Tensor) -> str:
    valid = ids[mask.bool()].tolist()
    return tokenizer.decode(valid, skip_special_tokens=True) if valid else ""


def _char_to_token_index(text: str, tokenizer, char_pos: int) -> Optional[int]:
    if char_pos < 0:
        return None
    try:
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
        for idx, (start, end) in enumerate(offsets):
            if start <= char_pos < end:
                return idx
        for idx, (start, end) in enumerate(offsets):
            if end >= char_pos:
                return idx
    except Exception:
        prefix = text[: char_pos + 1]
        tokens = tokenizer.encode(prefix, add_special_tokens=False)
        if tokens:
            return len(tokens) - 1
    return None


def _find_last_content_token(text: str, close_re: re.Pattern, tokenizer) -> Optional[int]:
    match = None
    for match in close_re.finditer(text or ""):
        pass
    if match is None:
        return None

    close_start = match.start()
    cursor = close_start - 1
    while cursor >= 0 and text[cursor].isspace():
        cursor -= 1
    if cursor < 0:
        return None
    return _char_to_token_index(text, tokenizer, cursor)


def _actual_to_absolute_position(token_idx: int, prompt_real_len: int, prompt_width: int) -> int:
    if token_idx < prompt_real_len:
        prompt_pad = max(0, prompt_width - prompt_real_len)
        return prompt_pad + token_idx
    return prompt_width + (token_idx - prompt_real_len)


def extract_alignment_examples(
    tokenizer,
    last_hidden_state: torch.Tensor,
    prompt_ids: torch.Tensor,
    prompt_mask: torch.Tensor,
    completion_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    labels: Sequence[str],
) -> List[AlignmentExample]:
    """Extract h_r and E_doc from the last hidden state for a batch."""
    examples: List[AlignmentExample] = []
    batch = int(prompt_ids.size(0))
    prompt_width = int(prompt_ids.size(1))

    for i in range(batch):
        prompt_text = decode_masked_sequence(tokenizer, prompt_ids[i], prompt_mask[i])
        completion_text = decode_masked_sequence(tokenizer, completion_ids[i], completion_mask[i])
        full_text = f"{prompt_text}{completion_text}"

        reasoning_actual = _find_last_content_token(full_text, THINK_CLOSE_RE, tokenizer)
        evidence_actual = _find_last_content_token(full_text, INFO_CLOSE_RE, tokenizer)

        prompt_real_len = int(prompt_mask[i].sum().item())
        reasoning_abs = None
        evidence_abs = None
        if reasoning_actual is not None:
            reasoning_abs = _actual_to_absolute_position(reasoning_actual, prompt_real_len=prompt_real_len, prompt_width=prompt_width)
        if evidence_actual is not None:
            evidence_abs = _actual_to_absolute_position(evidence_actual, prompt_real_len=prompt_real_len, prompt_width=prompt_width)

        reasoning_embed = None
        evidence_embed = None
        if reasoning_abs is not None and 0 <= reasoning_abs < last_hidden_state.size(1):
            reasoning_embed = last_hidden_state[i, reasoning_abs]
        if evidence_abs is not None and 0 <= evidence_abs < last_hidden_state.size(1):
            evidence_embed = last_hidden_state[i, evidence_abs]

        examples.append(
            AlignmentExample(
                reasoning_embed=reasoning_embed,
                evidence_embed=evidence_embed,
                reasoning_position=reasoning_abs,
                evidence_position=evidence_abs,
                label=labels[i] if i < len(labels) else "unknown",
                prompt_text=prompt_text,
                completion_text=completion_text,
            )
        )

    return examples


def _stack_negatives(embeddings: Sequence[torch.Tensor]) -> Optional[torch.Tensor]:
    items = [emb for emb in embeddings if emb is not None]
    if not items:
        return None
    return torch.stack(items, dim=0)


def info_nce_loss(anchor: torch.Tensor, positive: torch.Tensor, negatives: Optional[torch.Tensor], temperature: float = 0.1) -> torch.Tensor:
    """Compute a cosine InfoNCE loss for one anchor-positive pair."""
    anchor = F.normalize(anchor, dim=-1)
    positive = F.normalize(positive, dim=-1)
    pos_logit = torch.sum(anchor * positive, dim=-1, keepdim=True) / temperature

    if negatives is None or negatives.numel() == 0:
        logits = pos_logit
    else:
        negatives = F.normalize(negatives, dim=-1)
        neg_logits = torch.matmul(anchor.unsqueeze(0), negatives.transpose(0, 1)).squeeze(0) / temperature
        logits = torch.cat([pos_logit, neg_logits], dim=-1)

    targets = torch.zeros(1, dtype=torch.long, device=anchor.device)
    return F.cross_entropy(logits.unsqueeze(0), targets)


def compute_alignment_loss(examples: Sequence[AlignmentExample], temperature: float = 0.1) -> torch.Tensor:
    """Compute contrastive loss using opposite-label evidence embeddings as negatives."""
    device = None
    for example in examples:
        if example.reasoning_embed is not None:
            device = example.reasoning_embed.device
            break
        if example.evidence_embed is not None:
            device = example.evidence_embed.device
            break
    if device is None:
        return torch.tensor(0.0)

    personal_docs = [ex.evidence_embed for ex in examples if ex.label == "personal" and ex.evidence_embed is not None]
    factual_docs = [ex.evidence_embed for ex in examples if ex.label == "factual" and ex.evidence_embed is not None]

    losses: List[torch.Tensor] = []
    for example in examples:
        if example.reasoning_embed is None or example.evidence_embed is None:
            continue

        if example.label == "personal":
            negatives = _stack_negatives(factual_docs)
        elif example.label == "factual":
            negatives = _stack_negatives(personal_docs)
        else:
            negatives = None

        losses.append(
            info_nce_loss(
                anchor=example.reasoning_embed,
                positive=example.evidence_embed,
                negatives=negatives,
                temperature=temperature,
            )
        )

    if not losses:
        return torch.tensor(0.0, device=device)
    return torch.stack(losses).mean()
