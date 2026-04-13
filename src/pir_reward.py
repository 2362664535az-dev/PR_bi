#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pir_reward.py - Persona intervention reward utilities for dense process reward.
"""

import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch

# ---------- Optional deps ----------
_HAS_TRANSFORMERS = True
try:
    from transformers import AutoModelForCausalLM, AutoTokenizer
except Exception:
    _HAS_TRANSFORMERS = False


QUESTION_RE = re.compile(r"Question:\s*(.*?)(?:\n\s*\n|$)", re.S | re.I)
INFORMATION_RE = re.compile(r"<\s*information\s*>(.*?)</\s*information\s*>", re.S | re.I)
ANSWER_RE = re.compile(r"<\s*answer\s*>(.*?)</\s*answer\s*>", re.S | re.I)
SEARCH_RE = re.compile(r"<\s*search\s*>(.*?)</\s*search\s*>", re.S | re.I)
ANSWER_OPEN_RE = re.compile(r"<\s*answer\s*>(.*)$", re.S | re.I)
SEARCH_OPEN_RE = re.compile(r"<\s*search\s*>(.*)$", re.S | re.I)


@dataclass
class PIRTrace:
    """Cached PIR analysis for one prompt/completion pair."""

    reward: float
    dense_rewards: List[float]
    pir_scores: List[float]
    answer_token_span: Optional[Tuple[int, int]]
    search_token_spans: List[Tuple[int, int]] = field(default_factory=list)
    personal_token_indices: List[int] = field(default_factory=list)
    factual_token_indices: List[int] = field(default_factory=list)
    personal_score: float = 0.0
    factual_score: float = 0.0
    dominant_label: str = "unknown"
    persona: str = ""
    query: str = ""
    prompt_with_persona: str = ""
    prompt_without_persona: str = ""
    completion: str = ""


class PIRScorer:
    """Frozen causal LM scorer used to estimate token-level PIR."""

    def __init__(self, model_name: str, tokenizer=None, device: Optional[str] = None, dtype: Optional[str] = None):
        self.model_name = model_name
        self._tokenizer = tokenizer
        self._device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._dtype = dtype or ("float16" if self._device == "cuda" else "float32")
        self._model = None

    @property
    def tokenizer(self):
        self._ensure_loaded()
        return self._tokenizer

    @property
    def model(self):
        self._ensure_loaded()
        return self._model

    def _ensure_loaded(self):
        if not _HAS_TRANSFORMERS:
            raise RuntimeError("transformers is required for PIR dense reward scoring")
        if self._tokenizer is None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True, use_fast=True)
            if self._tokenizer.pad_token is None:
                self._tokenizer.pad_token = self._tokenizer.eos_token
        if self._model is None:
            torch_dtype = getattr(torch, self._dtype, None)
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                trust_remote_code=True,
                torch_dtype=torch_dtype,
            )
            self._model.eval()
            self._model.to(self._device)
            for param in self._model.parameters():
                param.requires_grad_(False)

    @torch.no_grad()
    def score_completion(self, prompt: str, completion: str) -> List[float]:
        """Return log-probabilities of completion tokens under the frozen scorer."""
        self._ensure_loaded()
        tok = self._tokenizer
        prompt_ids = tok.encode(prompt or "", add_special_tokens=False)
        completion_ids = tok.encode(completion or "", add_special_tokens=False)

        if not completion_ids:
            return []

        if not prompt_ids and tok.bos_token_id is not None:
            prompt_ids = [tok.bos_token_id]

        input_ids = torch.tensor([prompt_ids + completion_ids], device=self._device, dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        outputs = self._model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        logits = outputs.logits[:, -(len(completion_ids) + 1):-1, :]
        logps = torch.log_softmax(logits.float(), dim=-1)
        gathered = torch.gather(
            logps,
            dim=-1,
            index=torch.tensor(completion_ids, device=self._device, dtype=torch.long).view(1, -1, 1),
        )
        return gathered.squeeze(0).squeeze(-1).cpu().tolist()


_TRACE_CACHE: Dict[str, PIRTrace] = {}


def _stable_key(prompt: str, completion: str) -> str:
    norm_prompt = " ".join((prompt or "").split())
    norm_completion = " ".join((completion or "").split())
    data = f"{norm_prompt}\n<<<SEP>>>\n{norm_completion}".encode("utf-8", errors="ignore")
    return hashlib.sha1(data).hexdigest()


def store_pir_trace(prompt: str, completion: str, trace: PIRTrace):
    _TRACE_CACHE[_stable_key(prompt, completion)] = trace


def lookup_pir_trace(prompt: str, completion: str) -> Optional[PIRTrace]:
    return _TRACE_CACHE.get(_stable_key(prompt, completion))


def _append_jsonl(path: str, obj: Dict[str, Any]):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    except Exception:
        pass


def _extract_query(prompt: str) -> str:
    m = QUESTION_RE.search(prompt or "")
    if m:
        return m.group(1).strip()
    return (prompt or "").strip()


def _extract_persona(prompt: str, details: str = "") -> str:
    matches = list(INFORMATION_RE.finditer(prompt or ""))
    meaningful = [m.group(1).strip() for m in matches if m.group(1).strip() and m.group(1).strip().lower() != "and"]
    if meaningful:
        return meaningful[-1]
    return (details or "").strip()


def split_prompt_persona(prompt: str, details: str = "") -> Tuple[str, str, str, str]:
    """Return persona/query and intervention prompts."""
    query = _extract_query(prompt)
    persona = _extract_persona(prompt, details=details)
    prompt_with_persona = prompt or ""

    matches = list(INFORMATION_RE.finditer(prompt_with_persona))
    if matches:
        last_match = matches[-1]
        prompt_without_persona = (
            prompt_with_persona[:last_match.start()]
            + "<information>\n\n</information>"
            + prompt_with_persona[last_match.end():]
        )
    else:
        prompt_without_persona = prompt_with_persona.replace(persona, "").strip() if persona else prompt_with_persona
    return persona, query, prompt_with_persona, prompt_without_persona


def _token_spans_from_chars(text: str, spans: Sequence[Tuple[int, int]], tokenizer) -> List[Tuple[int, int]]:
    if not spans:
        return []

    try:
        enc = tokenizer(text or "", add_special_tokens=False, return_offsets_mapping=True)
        offsets = enc["offset_mapping"]
        out: List[Tuple[int, int]] = []
        for start, end in spans:
            token_ids = [
                idx for idx, (tok_start, tok_end) in enumerate(offsets)
                if tok_end > start and tok_start < end
            ]
            if token_ids:
                out.append((token_ids[0], token_ids[-1] + 1))
        return out
    except Exception:
        out = []
        for start, end in spans:
            prefix = text[:start]
            target = text[:end]
            start_tok = len(tokenizer.encode(prefix, add_special_tokens=False))
            end_tok = len(tokenizer.encode(target, add_special_tokens=False))
            if end_tok > start_tok:
                out.append((start_tok, end_tok))
        return out


def _answer_token_span(completion: str, tokenizer) -> Optional[Tuple[int, int]]:
    m = ANSWER_RE.search(completion or "")
    if m:
        spans = _token_spans_from_chars(completion, [(m.start(1), m.end(1))], tokenizer)
        return spans[0] if spans else None
    m_open = ANSWER_OPEN_RE.search(completion or "")
    if not m_open:
        return None
    spans = _token_spans_from_chars(completion, [(m_open.start(1), len(completion or ""))], tokenizer)
    return spans[0] if spans else None


def _search_token_spans(completion: str, tokenizer) -> List[Tuple[int, int]]:
    char_spans = [(m.start(), m.end()) for m in SEARCH_RE.finditer(completion or "")]
    if not char_spans:
        m_open = SEARCH_OPEN_RE.search(completion or "")
        if m_open:
            char_spans = [(m_open.start(), len(completion or ""))]
    return _token_spans_from_chars(completion, char_spans, tokenizer)


def _classify_tokens(
    pir_scores: Sequence[float],
    base_logps: Sequence[float],
    answer_span: Optional[Tuple[int, int]],
    pir_threshold: float,
    factual_eps: float,
    factual_logprob_threshold: float,
) -> Tuple[List[int], List[int]]:
    if answer_span is None:
        return [], []

    start, end = answer_span
    pt: List[int] = []
    ft: List[int] = []
    for idx in range(start, min(end, len(pir_scores))):
        pir = pir_scores[idx]
        lp = base_logps[idx] if idx < len(base_logps) else -math.inf
        if pir > pir_threshold:
            pt.append(idx)
        elif abs(pir) <= factual_eps and lp >= factual_logprob_threshold:
            ft.append(idx)
    return pt, ft


def _allocate_search_rewards(
    pir_scores: Sequence[float],
    search_spans: Sequence[Tuple[int, int]],
    personal_token_indices: Sequence[int],
    completion_token_count: int,
) -> List[float]:
    dense = [0.0] * completion_token_count
    if not search_spans:
        return dense

    grouped_gain = [0.0] * len(search_spans)
    search_ends = [span[1] for span in search_spans]

    for tok_idx in personal_token_indices:
        search_idx = -1
        for i, end in enumerate(search_ends):
            if tok_idx >= end:
                search_idx = i
        if search_idx >= 0:
            grouped_gain[search_idx] += max(0.0, float(pir_scores[tok_idx]))

    for (start, end), gain in zip(search_spans, grouped_gain):
        width = max(1, end - start)
        for pos in range(start, min(end, completion_token_count)):
            dense[pos] += gain / width

    return dense


def analyze_completion_pir(
    prompt: str,
    completion: str,
    scorer: PIRScorer,
    details: str = "",
    pir_threshold: float = 1.0,
    factual_eps: float = 0.25,
    factual_logprob_threshold: float = -5.0,
) -> PIRTrace:
    """Compute token-level PIR, classify PT/FT tokens, and allocate dense step rewards."""
    persona, query, prompt_with_persona, prompt_without_persona = split_prompt_persona(prompt, details=details)

    with_persona_logps = scorer.score_completion(prompt_with_persona, completion)
    without_persona_logps = scorer.score_completion(prompt_without_persona, completion)
    n_tok = min(len(with_persona_logps), len(without_persona_logps))
    pir_scores = [
        float(with_persona_logps[i] - without_persona_logps[i])
        for i in range(n_tok)
    ]

    tok = scorer.tokenizer
    answer_span = _answer_token_span(completion, tok)
    search_spans = _search_token_spans(completion, tok)
    pt_indices, ft_indices = _classify_tokens(
        pir_scores=pir_scores,
        base_logps=with_persona_logps,
        answer_span=answer_span,
        pir_threshold=pir_threshold,
        factual_eps=factual_eps,
        factual_logprob_threshold=factual_logprob_threshold,
    )
    dense_rewards = _allocate_search_rewards(
        pir_scores=pir_scores,
        search_spans=search_spans,
        personal_token_indices=pt_indices,
        completion_token_count=n_tok,
    )

    personal_score = sum(max(0.0, pir_scores[i]) for i in pt_indices)
    factual_score = float(len(ft_indices))
    dominant_label = "personal" if personal_score > factual_score else ("factual" if factual_score > 0 else "unknown")

    return PIRTrace(
        reward=float(sum(dense_rewards)),
        dense_rewards=dense_rewards,
        pir_scores=pir_scores,
        answer_token_span=answer_span,
        search_token_spans=search_spans,
        personal_token_indices=pt_indices,
        factual_token_indices=ft_indices,
        personal_score=float(personal_score),
        factual_score=float(factual_score),
        dominant_label=dominant_label,
        persona=persona,
        query=query,
        prompt_with_persona=prompt_with_persona,
        prompt_without_persona=prompt_without_persona,
        completion=completion,
    )


def _as_text(completion: Any) -> str:
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list):
        parts = []
        for item in completion:
            if isinstance(item, dict):
                parts.append(str(item.get("content", "")))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(completion)


def make_pir_dense_reward(args, tokenizer=None):
    """Create a GRPO-compatible reward function backed by PIR scoring."""
    scorer_holder: Dict[str, Any] = {"scorer": None}
    pir_threshold = float(getattr(args, "pir_threshold", 1.0))
    factual_eps = float(getattr(args, "pir_factual_eps", 0.25))
    factual_logprob_threshold = float(getattr(args, "pir_factual_logprob_threshold", -5.0))
    scorer_model = getattr(args, "pir_scorer_model", None) or getattr(args, "trl_policy_model", None)
    scorer_dtype = getattr(args, "pir_scorer_dtype", None) or getattr(args, "dtype", None)
    scorer_device = getattr(args, "pir_scorer_device", None) or "cpu"
    return_dense_arrays = bool(getattr(args, "pir_return_arrays", False))
    debug_log = bool(getattr(args, "debug_log_completions", False))
    debug_max_samples = int(getattr(args, "debug_log_max_samples", 2))
    outdir = getattr(args, "trl_save_dir", None) or "./trl_out"
    debug_path = os.path.join(outdir, "pir_debug.jsonl")

    def _get_scorer():
        scorer = scorer_holder["scorer"]
        if scorer is None:
            scorer = PIRScorer(
                model_name=scorer_model,
                tokenizer=tokenizer,
                dtype=scorer_dtype,
                device=scorer_device,
            )
            scorer_holder["scorer"] = scorer
        return scorer

    def pir_dense_reward(*, prompts=None, completions=None, details=None, **kwargs):
        comps = completions or kwargs.get("responses") or kwargs.get("outputs") or []
        prompt_list = prompts or [""] * len(comps)
        detail_list = details or kwargs.get("details") or [""] * len(comps)

        flat_prompts: List[str] = []
        flat_completions: List[str] = []
        flat_details: List[str] = []
        batched = bool(comps and isinstance(comps[0], list))

        if batched:
            for i, row in enumerate(comps):
                for completion in row:
                    flat_prompts.append(prompt_list[i] if i < len(prompt_list) else "")
                    flat_completions.append(_as_text(completion))
                    flat_details.append(detail_list[i] if i < len(detail_list) else "")
        else:
            flat_completions = [_as_text(c) for c in comps]
            flat_prompts = [prompt_list[i] if i < len(prompt_list) else "" for i in range(len(flat_completions))]
            flat_details = [detail_list[i] if i < len(detail_list) else "" for i in range(len(flat_completions))]

        rewards: List[Any] = []
        scorer = None
        try:
            scorer = _get_scorer()
        except Exception:
            scorer = None

        for idx, (prompt, completion) in enumerate(zip(flat_prompts, flat_completions)):
            trace: Optional[PIRTrace] = None
            if scorer is not None:
                try:
                    trace = analyze_completion_pir(
                        prompt=prompt,
                        completion=completion,
                        scorer=scorer,
                        details=flat_details[idx] if idx < len(flat_details) else "",
                        pir_threshold=pir_threshold,
                        factual_eps=factual_eps,
                        factual_logprob_threshold=factual_logprob_threshold,
                    )
                    store_pir_trace(prompt, completion, trace)
                except Exception:
                    trace = None

            if trace is None:
                trace = PIRTrace(
                    reward=0.0,
                    dense_rewards=[],
                    pir_scores=[],
                    answer_token_span=None,
                    dominant_label="unknown",
                    completion=completion,
                )
                store_pir_trace(prompt, completion, trace)

            rewards.append(trace.dense_rewards if return_dense_arrays else trace.reward)

            if debug_log and idx < debug_max_samples:
                _append_jsonl(debug_path, {
                    "ts": time.time(),
                    "sample_idx": idx,
                    "prompt": prompt,
                    "completion": completion,
                    "persona": trace.persona,
                    "query": trace.query,
                    "dominant_label": trace.dominant_label,
                    "reward": trace.reward,
                    "dense_rewards_nonzero": int(sum(1 for x in trace.dense_rewards if abs(x) > 1e-8)),
                    "answer_token_span": trace.answer_token_span,
                    "search_token_spans": trace.search_token_spans,
                    "personal_token_indices": trace.personal_token_indices[:64],
                    "factual_token_indices": trace.factual_token_indices[:64],
                    "personal_score": trace.personal_score,
                    "factual_score": trace.factual_score,
                    "prompt_without_persona": trace.prompt_without_persona,
                })

        if return_dense_arrays:
            return rewards

        tensor = torch.tensor(rewards, dtype=torch.float32)
        if batched:
            bsz = len(comps)
            width = len(comps[0]) if bsz else 0
            tensor = tensor.view(bsz, width)
        return tensor

    pir_dense_reward.__name__ = "pir_dense_reward"
    return pir_dense_reward
