"""Table 5, from the archived survey receipts and resolved training plans."""

import json
from pathlib import Path


def _shared(records, field):
    first = records[0][field]
    if any(record[field] != first for record in records):
        raise ValueError(f"Inconsistent {field} in the resolved plan")
    return first


def rows(root):
    root = Path(root)

    def read(name):
        return json.loads((root / name).read_text())

    data = "reproduce/v2/data"
    survey = read(f"{data}/survey_plan.json")["configs"]
    receipts = read(f"{data}/survey_receipts.json")
    fits = []
    for family in ["2026-11-26-gdn-component-adaptation", "2026-11-27-gdn-adaptation-context"]:
        fits.extend(read(f"results/{family}/resolved_plan.json")["configs"])

    models = [c["model"] for c in survey]
    trained = [r["training"] for r in survey]
    fit_models = [c["model"] for c in fits]
    schedules = [c["adaptation"] for c in fits]

    layers = _shared(models, "layers")
    width = _shared(models, "width")
    heads = _shared(models, "heads")
    mlp = _shared(models, "intermediate_size")
    key_dim = _shared(models, "key_dim")
    value_dim = int(key_dim * _shared(models, "expand_v"))
    fit_value_dim = int(_shared(fit_models, "key_dim") * _shared(fit_models, "expand_v"))
    # The cached short convolutions cover all key, query and value channels.
    channels = layers * heads * (2 * key_dim + value_dim)
    cache_size = _shared([r["model"] for r in receipts], "convolution_cache_elements_per_series")
    conv_width, remainder = divmod(cache_size, channels)
    if remainder:
        raise ValueError("Convolution cache does not have an integer kernel width")

    steps = _shared(trained, "steps")
    positions = _shared(trained, "total_training_tokens")
    positions_per_step = _shared(trained, "tokens_per_step")
    if (steps * positions_per_step != positions
            or _shared(receipts, "completed_steps") != steps
            or _shared(receipts, "training_positions") != positions):
        raise ValueError("Training plan and receipts disagree")
    batches = sorted({(t["lengths"][0], t["batch_size"], t["microbatch_size"]) for t in trained})
    acc = _shared(trained, "gradient_accumulation_steps")
    if any(length * batch != positions_per_step or micro * acc != batch for length, batch, micro in batches):
        raise ValueError("Inconsistent microbatch or position accounting")

    by_steps = {s["steps"]: sorted({f["length"] for f in schedules if f["steps"] == s["steps"]})
                for s in schedules}
    if by_steps != {250: [8192], 1000: [4096, 8192, 16384]}:
        raise ValueError(f"Unexpected adaptation lengths or durations: {by_steps}")
    warmup_steps = {}
    for s in schedules:
        steps_warm, remainder = divmod(s["warmup_positions"], s["tokens_per_step"])
        if remainder or warmup_steps.setdefault(s["steps"], steps_warm) != steps_warm:
            raise ValueError("Inconsistent adaptation warmup")
    if (_shared(trained + schedules, "schedule") != "warmup_cosine"
            or not _shared(schedules, "fresh_optimizer")
            or _shared(models, "precision") != "bfloat16"
            or _shared(models, "dtype") != "float32"):
        raise ValueError("Unexpected optimizer schedule or compute precision")

    lr, floor = _shared(trained, "learning_rate"), _shared(trained, "min_learning_rate")
    fit_lr, fit_floor = _shared(schedules, "learning_rate"), _shared(schedules, "min_learning_rate")
    optim = _shared(trained + schedules, "optimizer")
    betas = tuple(_shared(trained + schedules, "betas"))
    eps = _shared(trained + schedules, "eps")
    clip = _shared(trained + schedules, "grad_clip")
    decay = _shared(trained + schedules, "weight_decay")
    pos_warm = _shared(trained, "warmup_positions")
    return [
        ["Setting", "Value"],
        ["Backbone", f"{layers} layers; width {width}; {heads} heads; MLP width {mlp}; convolution width {conv_width}"],
        ["Head dimensions", f"{key_dim} key channels; {value_dim} value channels in survey, {fit_value_dim} in GDN interventions"],
        ["Training budget", f"{steps:,} steps; {positions / 1e6:g}M positions; histories " + " or ".join(f"{n:,}" for n, _, _ in batches)],
        ["Batch / microbatch", "; ".join(f"{batch} / {micro} at {length:,}" for length, batch, micro in batches) + f"; {acc} accumulation steps"],
        ["Optimizer", f"{optim} {betas}, epsilon {eps:g}; weight decay {decay:g}; clip norm {clip:g}"],
        ["Learning rate", f"{lr:g} peak, {floor:g} floor; {pos_warm / 1e6:g}M-position linear warmup, then cosine decay"],
        ["Precision", "BF16 backbone; FP32 regression readout and loss"],
        ["Fine-tuning", f"Fresh {optim}, peak LR {fit_lr:g}, cosine decay to {fit_floor:g}. "
         f"The 250-step fit at 8k uses {warmup_steps[250]} warmup steps. "
         f"The 1,000-step fits at 4k, 8k and 16k use {warmup_steps[1000]}."],
    ]
