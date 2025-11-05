from math import cos, pi

def get_lr_cosine_schedule(
    it: int,
    max_learning_rate: float,
    min_learning_rate: float,
    warmup_iters: int,
    cosine_cycle_iters: int,
):
    if it < warmup_iters:
        return max_learning_rate * it / warmup_iters
    elif warmup_iters <= it <= cosine_cycle_iters:
        return (
            min_learning_rate
            + 0.5 * (max_learning_rate - min_learning_rate)
            * (1 + cos(pi * (it - warmup_iters) / (cosine_cycle_iters - warmup_iters)))
        )
    else:
        return min_learning_rate