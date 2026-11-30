from __future__ import annotations

import torch

from dipawm.data.schemas import ContextEncoding
from dipawm.models.dynamics import MeanFlowDynamicsAdapter
from dipawm.symlog import SymLogTwoHotLoss


def test_adapter_reward_is_the_mean_of_the_predicted_distribution() -> None:
    # Two equally likely rewards far apart: the prediction must be their mean (-44),
    # not an average taken in symlog space (which would give about -4.5).
    num_bins = 255
    bins = SymLogTwoHotLoss(num_bins).decode(torch.eye(num_bins).log()).squeeze(-1)
    probs = torch.zeros(num_bins)
    for reward in (2.0, -90.0):
        upper = int(torch.searchsorted(bins, torch.tensor(reward)))
        upper_weight = (reward - bins[upper - 1]) / (bins[upper] - bins[upper - 1])
        probs[upper - 1] += 0.5 * (1.0 - upper_weight)
        probs[upper] += 0.5 * upper_weight

    adapter = MeanFlowDynamicsAdapter(
        obs_dim=3, act_dim=2, hidden_dim=16, depth=1, num_heads=2,
        prediction_horizon=2, num_reward_bins=num_bins,
    )
    with torch.no_grad():
        # reward_head.weight is zero-initialised, so the bias alone sets the logits.
        adapter.reward_head.bias.copy_(probs.log())
        prediction = adapter(
            context=ContextEncoding(tokens=torch.zeros(4, 1, 16), pooled=torch.zeros(4, 16)),
            noisy_future_states=torch.randn(4, 2, 3),
            future_actions=torch.randn(4, 2, 2),
            r=torch.zeros(4),
            t=torch.ones(4),
        )

    torch.testing.assert_close(prediction.pred_rewards, torch.full((4, 2, 1), -44.0), rtol=1e-4, atol=0.0)
