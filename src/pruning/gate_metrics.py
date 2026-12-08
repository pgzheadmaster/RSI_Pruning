"""Token-weighted WikiText2 PPL and zero-shot choice log-likelihood."""

from __future__ import annotations

import inspect
import json
import math
import string
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from torch.nn import functional as F

from .benchmark_data import CHOICE_TASKS, GATE_FILES


@dataclass
class Question:
    tokens: list[int]
    choices: int
    answer: int


class GateMetrics:
    """Encode the fixed Gate once and score every mask with the same inputs."""

    def __init__(
        self, model, tokenizer, gate: Path, *,
        ppl_tokens: int, questions_per_task: int, context_length: int, batch_size: int,
    ) -> None:
        if min(ppl_tokens, questions_per_task, context_length, batch_size) < 1:
            raise ValueError("Gate sizes, context length and batch size must be positive.")
        self.model = model
        self.device = model.get_input_embeddings().weight.device
        self.context_length = context_length
        self.batch_size = batch_size
        self.pad = tokenizer.pad_token_id
        if self.pad is None:
            self.pad = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
        parameters = inspect.signature(model.forward).parameters
        self.logit_kwarg = next(
            (name for name in ("logits_to_keep", "num_logits_to_keep") if name in parameters),
            None,
        )
        self.wiki = tokenizer.encode(
            (gate / GATE_FILES["wikitext2"]).read_text(encoding="utf-8"), add_special_tokens=False,
        )[:ppl_tokens + 1]
        if len(self.wiki) != ppl_tokens + 1:
            raise ValueError(f"WikiText2 Gate has fewer than {ppl_tokens} predicted tokens.")

        self.questions = {}
        self.truncated = {}
        self.labels: list[list[int]] = []
        for name in CHOICE_TASKS:
            items = (gate / GATE_FILES[name]).read_text(encoding="utf-8").splitlines()
            if len(items) < questions_per_task:
                raise ValueError(f"{name} Gate has fewer than {questions_per_task} prepared items.")
            self.questions[name] = []
            self.truncated[name] = 0
            for item in map(json.loads, items[:questions_per_task]):
                choices = item["choices"]
                while len(self.labels) < len(choices):
                    letter = string.ascii_uppercase[len(self.labels)]
                    token_ids = tokenizer.encode(" " + letter, add_special_tokens=False)
                    if not token_ids or token_ids in self.labels:
                        raise ValueError("Tokenizer must distinguish the answer letters.")
                    self.labels.append(token_ids)
                options = "\n".join(f"{letter}. {text}" for letter, text in zip(string.ascii_uppercase, choices))
                prompt = f"{item['question']}\n{options}\nAnswer:"
                tokens = tokenizer.encode(prompt, add_special_tokens=False)
                bos = tokenizer.bos_token_id
                if bos is not None:
                    tokens = [bos, *tokens]
                maximum = context_length - max(map(len, self.labels[:len(choices)])) + 1
                if not tokens or maximum < 1:
                    raise ValueError(f"No context remains for the question prompt in {name}.")
                if len(tokens) > maximum:
                    self.truncated[name] += 1
                    tokens = tokens[-maximum:]
                self.questions[name].append(Question(tokens, len(choices), item["answer"]))

    def _logits(self, rows: list[list[int]], keep: int) -> torch.Tensor:
        length = max(map(len, rows))
        inputs = torch.full((len(rows), length), self.pad, dtype=torch.long)
        attention = torch.zeros_like(inputs)
        for i, tokens in enumerate(rows):
            inputs[i, -len(tokens):] = torch.tensor(tokens, dtype=torch.long)
            attention[i, -len(tokens):] = 1
        kwargs = {self.logit_kwarg: keep} if self.logit_kwarg else {}
        result = self.model(
            input_ids=inputs.to(self.device), attention_mask=attention.to(self.device),
            use_cache=False, return_dict=True, **kwargs,
        )
        return result.logits[:, -keep:, :]

    def perplexity(self) -> dict:
        total_nll = 0.0
        tokens = len(self.wiki) - 1
        for start in range(0, tokens, self.context_length):
            end = min(start + self.context_length, tokens)
            logits = self._logits([self.wiki[start:end]], end - start)[0]
            targets = torch.tensor(self.wiki[start + 1:end + 1], device=logits.device)
            losses = F.cross_entropy(logits.float(), targets, reduction="none")
            total_nll += losses.sum(dtype=torch.float64).item()
        mean_nll = total_nll / tokens
        if not math.isfinite(mean_nll):
            raise ValueError("PPL has a non-finite token loss.")
        return {"ppl": math.exp(mean_nll), "mean_nll": mean_nll, "scored_tokens": tokens}

    def _predict(self, questions: list[Question]) -> list[int]:
        options = max(question.choices for question in questions)
        if all(len(label) == 1 for label in self.labels[:options]):
            logits = self._logits([question.tokens for question in questions], 1)[:, 0, :]
            letter_ids = [label[0] for label in self.labels[:options]]
            # The softmax denominator is shared by all single-token choices.
            scores = logits[:, letter_ids].float().tolist()
        else:
            requests = [
                (i, label, question.tokens + label[:-1])
                for i, question in enumerate(questions)
                for label in self.labels[:question.choices]
            ]
            scores = [[] for _ in questions]
            for start in range(0, len(requests), self.batch_size):
                batch = requests[start:start + self.batch_size]
                keep = max(len(label) for _, label, _ in batch)
                logits = self._logits([tokens for _, _, tokens in batch], keep).float()
                for j, (i, label, _) in enumerate(batch):
                    targets = torch.tensor(label, device=logits.device)
                    loss = F.cross_entropy(logits[j, -len(label):], targets, reduction="sum")
                    scores[i].append(-loss.item())
        chosen = []
        for question, row in zip(questions, scores, strict=True):
            row = row[:question.choices]
            if not all(map(math.isfinite, row)):
                raise ValueError("A Gate choice has a non-finite log-likelihood.")
            chosen.append(max(range(len(row)), key=row.__getitem__))
        return chosen

    def accuracy(self, questions: list[Question]) -> dict:
        correct = 0
        for start in range(0, len(questions), self.batch_size):
            batch = questions[start:start + self.batch_size]
            predictions = self._predict(batch)
            correct += sum(prediction == question.answer for prediction, question in zip(predictions, batch, strict=True))
        return {"correct": correct, "questions": len(questions), "accuracy": correct / len(questions)}

    @torch.inference_mode()
    def score(self, *, measure=None) -> dict:
        measure_metric = measure or (lambda _name, metric: metric())
        ppl = measure_metric("wikitext2", self.perplexity)
        benchmarks = {
            name: measure_metric(name, partial(self.accuracy, questions))
            for name, questions in self.questions.items()
        }
        average = sum(row["accuracy"] for row in benchmarks.values()) / len(benchmarks)
        return {"wikitext2": ppl, "benchmarks": benchmarks, "mean_accuracy": average}

