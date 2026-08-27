"""Deterministic token-to-expert routing distributions."""

import math
import random


def _weighted_sample_without_replacement(rng, weights, count):
    available = list(enumerate(weights))
    chosen = []
    for _ in range(count):
        total = sum(weight for _, weight in available)
        point = rng.random() * total
        running = 0.0
        selected = len(available) - 1
        for index, (_, weight) in enumerate(available):
            running += weight
            if running >= point:
                selected = index
                break
        expert, _ = available.pop(selected)
        chosen.append(expert)
    return chosen


def expert_weights(experts, distribution="uniform", std=0.032,
                   alpha=1.5):
    experts = int(experts)
    if distribution == "uniform":
        return [1.0] * experts
    if distribution == "normal":
        # Evenly spaced phases create a deterministic zero-mean load pattern.
        # The paper's std is a routing-level parameter rather than a literal
        # probability std; scaling by ten reproduces the reported mild skew.
        amplitude = min(0.85, max(0.0, float(std) * 10.0))
        return [
            max(1.0e-6, 1.0 + amplitude * math.sin(
                2.0 * math.pi * index / experts
            ))
            for index in range(experts)
        ]
    if distribution == "powerlaw":
        return [1.0 / ((index + 1.0) ** float(alpha))
                for index in range(experts)]
    raise ValueError("distribution must be uniform, normal, or powerlaw")


def route_tokens(num_tokens, experts, topk, seed=7,
                 distribution="uniform", std=0.032, alpha=1.5):
    num_tokens = int(num_tokens)
    experts = int(experts)
    topk = int(topk)
    if num_tokens <= 0 or experts <= 0 or not 0 < topk <= experts:
        raise ValueError("invalid token/expert/topk configuration")
    rng = random.Random(int(seed))
    weights = expert_weights(experts, distribution, std, alpha)
    result = {}
    for token_id in range(num_tokens):
        chosen = _weighted_sample_without_replacement(rng, weights, topk)
        raw = [1.0 + ((token_id * 17 + expert * 13) % 11) / 20.0
               for expert in chosen]
        total = sum(raw)
        result[token_id] = [
            (expert, weight / total) for expert, weight in zip(chosen, raw)
        ]
    return result


def load_counts(assignments, experts):
    counts = [0] * int(experts)
    for routes in assignments.values():
        for expert, _ in routes:
            counts[int(expert)] += 1
    return counts
