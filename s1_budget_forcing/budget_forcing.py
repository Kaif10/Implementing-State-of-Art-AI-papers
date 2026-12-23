"""
budget_forcing.py — the heart of s1: Simple Test-Time Scaling (Muennighoff et al., 2025).

"Budget forcing" is a decoding-time intervention that controls *how long* a
reasoning model thinks, with no retraining:

  * LENGTHEN  — when the model tries to stop thinking (emits the end-of-thinking
                delimiter, or ends its turn outright), we suppress it and append
                "Wait" so it keeps going.
                More thinking -> more test-time compute -> (often) better answers.

  * SHORTEN   — if the model exceeds a thinking-token budget, we force the
                end-of-thinking delimiter plus an answer cue ("Final Answer:")
                to cut reasoning off and make it answer.

That is the entire idea. Everything below is plumbing around those two moves.

This works with any "reasoning" chat model that wraps its chain-of-thought in a
delimiter. We default to DeepSeek-R1-Distill (which uses <think> ... </think>).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import warnings

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class Result:
    question: str
    thinking: str           # the (possibly forced) chain-of-thought
    answer: str             # text after the end-of-thinking delimiter
    thinking_tokens: int    # how many tokens of thinking were generated
    waits_injected: int     # how many times we forced "Wait" (the scaling knob)
    capped: bool            # True if the budget ran out before the model (and any
                            # requested waits) finished thinking
    full_text: str = field(repr=False)  # everything, for debugging


def pick_device_and_dtype():
    if torch.cuda.is_available():
        return "cuda", torch.bfloat16
    if torch.backends.mps.is_available():
        return "mps", torch.float16
    return "cpu", torch.float32


class BudgetForcer:
    """Wraps a HF causal LM and applies budget forcing during generation."""

    def __init__(
        self,
        model_name: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
        device: str | None = None,
        dtype: torch.dtype | str | None = None,   # e.g. torch.float32 or "float32"
        think_open: str = "<think>",
        think_close: str = "</think>",
    ):
        auto_device, auto_dtype = pick_device_and_dtype()
        self.device = device or auto_device
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype)
        self.dtype = dtype or auto_dtype
        self.think_open = think_open
        self.think_close = think_close

        print(f"[s1] loading {model_name} on {self.device} ({self.dtype}) ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=self.dtype
        ).to(self.device)
        self.model.eval()
        # Every id that ends generation (some chat models declare several).
        self.eos_ids = {self.tokenizer.eos_token_id}
        gen_eos = self.model.generation_config.eos_token_id
        self.eos_ids.update(gen_eos if isinstance(gen_eos, list) else [gen_eos])
        self.eos_ids.discard(None)

    # --- prompt construction -------------------------------------------------

    def _build_prefix(self, question: str, system_prompt: str | None) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": question})
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        # Make sure we have actually *entered* the thinking block. Some chat
        # templates already append "<think>"; if not, we add it ourselves.
        if not text.rstrip().endswith(self.think_open):
            text += f"{self.think_open}\n"
        return text

    # --- one chunk of greedy/sampled generation ------------------------------

    @torch.no_grad()
    def _generate_segment(self, text: str, max_new_tokens: int, sample, temperature, top_p, *, stop_thinking=True):
        enc = self.tokenizer(text, return_tensors="pt", add_special_tokens=False)
        ids = enc.input_ids.to(self.device)
        out = self.model.generate(
            ids,
            attention_mask=enc.attention_mask.to(self.device),
            max_new_tokens=max(1, max_new_tokens),
            do_sample=sample,
            # None clears the checkpoint's sampling defaults when decoding greedily.
            temperature=temperature if sample else None,
            top_p=top_p if sample else None,
            top_k=None,
            stop_strings=[self.think_close] if stop_thinking else None,   # stop as soon as it tries to end thinking
            tokenizer=self.tokenizer,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        new_ids = out[0][ids.shape[1]:]
        n_new = int(new_ids.shape[0])
        # Drop the trailing end-of-sequence token(s), whichever EOS id was used.
        while new_ids.shape[0] and int(new_ids[-1]) in self.eos_ids:
            new_ids = new_ids[:-1]
        # Preserve the thinking delimiter even when the tokenizer marks it special.
        seg = self.tokenizer.decode(new_ids, skip_special_tokens=not stop_thinking)
        return seg, n_new

    def _answer(self, text, max_new_tokens, sample, temperature, top_p) -> str:
        answer, _ = self._generate_segment(
            text, max_new_tokens, sample, temperature, top_p, stop_thinking=False
        )
        # The answer segment may still contain the delimiter; strip it.
        return answer.replace(self.think_close, "").strip()

    # --- the public entry point: generate with budget forcing ----------------

    def generate(
        self,
        question: str,
        max_thinking_tokens: int = 4096,   # SHORTEN knob: hard cap on thinking
        num_ignore: int = 0,               # LENGTHEN knob: how many times to force "Wait"
        wait_phrase: str = "Wait",
        answer_cue: str = "Final Answer:",  # appended when WE end the thinking ("" disables)
        answer_max_tokens: int = 512,
        system_prompt: str | None = None,
        sample: bool = False,              # greedy by default -> reproducible demos
        temperature: float = 0.6,
        top_p: float = 0.95,
        verbose: bool = False,
    ) -> Result:
        if max_thinking_tokens < 1 or answer_max_tokens < 1:
            raise ValueError("thinking and answer token budgets must be positive")
        if num_ignore < 0:
            raise ValueError("num_ignore must be nonnegative")
        if num_ignore and not wait_phrase.strip():
            raise ValueError("wait_phrase must not be empty when extending thinking")
        prefix = self._build_prefix(question, system_prompt)
        running = prefix
        thinking = ""
        budget_left = max_thinking_tokens
        waits_left = num_ignore
        waits_done = 0
        capped = False

        while True:
            seg, n_new = self._generate_segment(
                running, budget_left, sample, temperature, top_p
            )
            budget_left -= n_new

            # The model tries to stop thinking either by emitting the delimiter
            # or by ending its turn (EOS) with budget to spare. Both count as an
            # end-of-thinking attempt, so both can be answered with "Wait".
            closed = self.think_close in seg
            before = seg.split(self.think_close)[0]
            thinking += before
            running += before

            if not closed and budget_left <= 0:
                # SHORTEN: ran out of thinking budget -> force the model to answer.
                capped = True
                if verbose:
                    print("\n[s1] thinking budget exhausted -> forcing answer ...")
            elif waits_left > 0 and budget_left > 0:
                # LENGTHEN: drop the delimiter, inject "Wait", keep thinking.
                waits_left -= 1
                waits_done += 1
                running += " " + wait_phrase
                thinking += " " + wait_phrase
                if verbose:
                    print(f"\n[s1] forcing more thought (wait #{waits_done}) ...")
                continue
            elif waits_left > 0:
                # A requested "Wait" could not be honoured: no budget left.
                capped = True

            if closed:
                # Accept the model's own end of thinking.
                running += self.think_close
                cue_added = False
            else:
                # We end the thinking ourselves (budget, or EOS without a
                # delimiter): append the delimiter and, as in the paper, a cue.
                running += f"\n{self.think_close}\n{answer_cue}"
                cue_added = bool(answer_cue)
            break

        # Now generate the final answer (after </think>), stopping at EOS.
        answer = self._answer(running, answer_max_tokens, sample, temperature, top_p)
        if not answer and answer_cue and not cue_added:
            # The model ended its turn right after its own delimiter. Retry once
            # with the answer cue rather than returning nothing.
            running += f"\n{answer_cue}"
            answer = self._answer(running, answer_max_tokens, sample, temperature, top_p)
        if not answer:
            warnings.warn("[s1] the model produced an empty answer", RuntimeWarning, stacklevel=2)
        running += answer

        thinking_tokens = max_thinking_tokens - budget_left
        return Result(
            question=question,
            thinking=thinking.strip(),
            answer=answer,
            thinking_tokens=thinking_tokens,
            waits_injected=waits_done,
            capped=capped,
            full_text=running,
        )
