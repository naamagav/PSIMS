"""Best-state storage policy for Phase 1 and Phase 3 image training."""

import copy


def snapshot_best_state(model, on_device=False):
    """Clone state independently of live weights; keep the legacy CPU default."""
    return {
        name: value.detach().clone() if on_device else value.cpu().clone()
        for name, value in model.state_dict().items()
    }


def checkpoint_state(state, portable=False):
    """Copy device-retained state to CPU at the save; the snapshot stays on device."""
    if not portable:
        return state
    result = copy.copy(state)
    for name, value in state.items():
        result[name] = value.detach().cpu()
    return result
