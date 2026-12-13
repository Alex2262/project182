"""Device-resident inputs and predictions for frozen, cached evaluation."""
import time

import torch


def transition_tokens(values, start, stop):
    """Preserve tokens_at's adjacent-observation ordering and FP32 conversion."""
    return torch.stack((values[:, start:stop], values[:, start + 1:stop + 1]), dim=-1)


@torch.no_grad()
def predict_batch(model, values, histories, chunk, deadline=float('inf')):
    """One independent batch; carry caches across nested queries, never batches."""
    if chunk < 1 or not histories or any(a >= b for a, b in zip([0] + list(histories), histories)):
        raise ValueError('Positive chunk and strictly increasing positive histories required')
    if histories[-1] >= values.shape[1]:
        raise ValueError('Missing final observed value')
    prediction = values.new_empty((len(values), len(histories)), dtype=torch.float32)
    cache = None
    last = 0
    for j, history in enumerate(histories):
        while last < history:
            if time.monotonic() > deadline:
                raise TimeoutError('Approved evaluation worker limit approached')
            stop = min(history, last + chunk)
            pred, cache = model(transition_tokens(values, last, stop), states=cache, return_state=True)
            last = stop
        prediction[:, j] = pred[:, -1]
    return prediction
