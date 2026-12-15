import math
import os
import time

import torch
import torch.nn.functional as F
from tqdm import tqdm

from configs.training import TrainingConfig
from src.pretraining.evaluator import evaluate
from src.utils.logger import get_logger
from src.utils.model_loader import clean_state_dict

logger = get_logger(__name__)

SEQ_LENGTH = TrainingConfig.seq_length
BATCH_SIZE = TrainingConfig.batch_size

GRAD_ACCUM_STEPS = TrainingConfig.grad_accum_steps

EVAL_EVERY = TrainingConfig.eval_every
SAVE_EVERY = TrainingConfig.save_every
LOG_EVERY = TrainingConfig.log_every

# Offset applied to the training-data seed per completed step on resume, so a
# resumed run draws a fresh shuffle instead of replaying the start of the data.
RESUME_SEED_STRIDE = 7919


def _unwrap(model):
    """Return the underlying module of a torch.compile'd model."""
    return getattr(model, "_orig_mod", model)


def training(
    model,
    model_config,
    stable_loaders,  # Tuple: (train, val)
    logic_loaders,  # Tuple: (train, val)
    optimizer,
    lr_scheduler,
    device,
    save_path,
    target_total_tokens,
    token_switch_threshold,
    resume_checkpoint=None,
    eval_every=EVAL_EVERY,
    save_every=SAVE_EVERY,  # Save checkpoints at n steps
    log_every=LOG_EVERY,
    grad_accum_steps=GRAD_ACCUM_STEPS,
    max_grad_norm=1.0,
):
    device_str = device if isinstance(device, str) else device.type
    model = model.to(device)
    raw_model = _unwrap(model)

    # State variables
    step = 0
    global_tokens = 0

    stable_train, stable_val = stable_loaders
    logic_train, logic_val = logic_loaders

    if resume_checkpoint and os.path.exists(resume_checkpoint):
        ckpt = torch.load(resume_checkpoint, map_location=device, weights_only=True)
        # Older checkpoints were saved from the compiled wrapper.
        raw_model.load_state_dict(clean_state_dict(ckpt["model_state"]))
        optimizer.load_state_dict(ckpt["optimizer_state"])
        lr_scheduler.load_state_dict(ckpt["scheduler_state"])
        step = ckpt["step"]
        global_tokens = ckpt["global_tokens"]
        if "torch_rng_state" in ckpt:
            torch.set_rng_state(ckpt["torch_rng_state"].cpu())
        logger.info(f"Resumed from step {step} ({global_tokens/1e9:.3f}B tokens)")

        # The datasets are seeded deterministically and their position is
        # not checkpointed; reseed so we don't replay the same windows.
        # Must happen before the first iter() so (persistent) workers see it.
        for loader in (stable_train, logic_train):
            loader.dataset.seed += step * RESUME_SEED_STRIDE
    else:
        logger.info("Starting fresh training run")

    using_logic_data = global_tokens >= token_switch_threshold
    active_train_loader = logic_train if using_logic_data else stable_train
    active_train_iter = iter(active_train_loader)

    def save_ckpt(name):
        path = os.path.join(save_path, f"{name}.pt")
        tmp = f"{path}.tmp"
        try:
            torch.save({
                "step": step,
                "global_tokens": global_tokens,
                "model_config": model_config.to_dict(),
                # Save the uncompiled module so keys have no `_orig_mod.` prefix.
                "model_state": raw_model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": lr_scheduler.state_dict(),
                "torch_rng_state": torch.get_rng_state(),
            }, tmp)
            os.replace(tmp, path)
        except OSError as e:
            logger.error(f"Failed to save checkpoint to {path}: {e}")

    def run_eval():
        losses = {
            "stable": evaluate(model, stable_val, device),
            "logic": evaluate(model, logic_val, device),
        }
        model.train()  # Return to training mode after eval
        return losses

    def next_batch():
        nonlocal active_train_iter
        try:
            return next(active_train_iter)
        except StopIteration:
            # Re-initialize the active iterator if the data is exhausted
            active_train_iter = iter(active_train_loader)
            return next(active_train_iter)

    model.train()
    optimizer.zero_grad(set_to_none=True)

    # Calculate total steps for the progress bar
    tokens_per_step = BATCH_SIZE * SEQ_LENGTH * grad_accum_steps
    total_steps = target_total_tokens // tokens_per_step
    pbar = tqdm(total=total_steps, initial=step, desc="Training")

    # Running loss sums are kept on the device to avoid a GPU->CPU sync on
    # every micro-batch; they are only read back when logging.
    log_loss_sum = torch.zeros((), device=device)
    window_loss_sum = torch.zeros((), device=device)
    window_steps = 0
    log_steps = 0
    log_tokens = 0
    log_t0 = time.perf_counter()

    # Each iteration is one full optimizer step, so a run never ends with a
    # partially accumulated (and discarded) gradient.
    while global_tokens < target_total_tokens:

        # phase switching
        if global_tokens >= token_switch_threshold and not using_logic_data:
            logger.info("--- TOKEN SWITCH THRESHOLD REACHED. SWAPPING TO LOGIC DATA ---")
            active_train_loader = logic_train
            active_train_iter = iter(active_train_loader)
            using_logic_data = True

        step_loss = torch.zeros((), device=device)
        for _ in range(grad_accum_steps):
            input_seq, tar_seq = next_batch()
            input_seq = input_seq.to(device, non_blocking=True)
            tar_seq = tar_seq.to(device, non_blocking=True)
            global_tokens += input_seq.numel()
            log_tokens += input_seq.numel()

            with torch.amp.autocast(device_type=device_str, dtype=torch.bfloat16, enabled=(device_str == "cuda")):
                logits = model(input_seq).logits
                B, T, V = logits.shape
                loss = F.cross_entropy(logits.view(B * T, V), tar_seq.view(B * T))

            # Scale loss for gradient accumulation
            (loss / grad_accum_steps).backward()
            step_loss += loss.detach()

        step_loss /= grad_accum_steps
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)

        # One sync per optimizer step: refuse to apply a non-finite update so
        # the weights (and the last checkpoint) stay intact.
        if not torch.isfinite(grad_norm):
            raise RuntimeError(
                f"Non-finite gradient norm ({grad_norm.item()}) at step {step}, "
                f"loss={step_loss.item()} — training diverged."
            )

        optimizer.step()
        lr_scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        step += 1
        pbar.update(1)
        log_loss_sum += step_loss
        window_loss_sum += step_loss
        log_steps += 1
        window_steps += 1

        if step % log_every == 0:
            elapsed = time.perf_counter() - log_t0
            train_loss = (log_loss_sum / log_steps).item()
            if not math.isfinite(train_loss):
                raise RuntimeError(f"Loss is {train_loss} at step {step} — training diverged.")
            logger.info(
                f"Step {step} | Loss: {train_loss:.4f} | Grad norm: {grad_norm.item():.3f} | "
                f"LR: {optimizer.param_groups[0]['lr']:.2e} | "
                f"Tok/s: {log_tokens / max(elapsed, 1e-9):,.0f}"
            )
            log_loss_sum.zero_()
            log_steps = 0
            log_tokens = 0
            log_t0 = time.perf_counter()

        if step % eval_every == 0:
            val = run_eval()
            avg_train = (window_loss_sum / max(window_steps, 1)).item()
            phase_name = "LOGIC" if using_logic_data else "STABLE"

            logger.info(
                f"Step {step} | Phase: {phase_name} | Tokens: {global_tokens/1e9:.3f}B | "
                f"Train Loss: {avg_train:.4f} | Val Loss (stable): {val['stable']:.4f} | "
                f"Val Loss (logic): {val['logic']:.4f} | LR: {optimizer.param_groups[0]['lr']:.2e}"
            )

            window_loss_sum.zero_()
            window_steps = 0

            save_ckpt("checkpoint_latest")
            # Don't count eval/checkpoint time against throughput.
            log_t0 = time.perf_counter()
            log_tokens = 0
            log_loss_sum.zero_()
            log_steps = 0

        if step % save_every == 0:
            save_ckpt(f"checkpoint_step_{step}")

    pbar.close()

    # Final save and eval at the end of all tokens
    final_val = run_eval()
    logger.info(
        f"Training Complete! Final Val Loss (stable): {final_val['stable']:.4f} | "
        f"(logic): {final_val['logic']:.4f}"
    )
    save_ckpt("checkpoint_final")
