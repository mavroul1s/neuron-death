"""Adapter to Dohare et al.'s official feed-forward GnT (pinned in the protocol)."""
import torch


class ContinualBackprop:
    def __init__(self, model, optimizer, settings):
        from lop.algos.gnt import GnT

        # GnT indexes alternating affine/activation modules, ending in logits.
        # Upstream GnT takes this parameter to compute reset bounds. This MLP
        # initializes GELU with the same Kaiming gain as ReLU.
        allowed = ("relu", "gelu") if settings.get("allow_gelu", False) else ("relu",)
        if (model.activation_name not in allowed or model.norm_name != "none"
                or model.dropout_p or any(layer.weight.ndim != 2 for layer in model.linears)
                or not isinstance(optimizer, torch.optim.SGD)):
            raise ValueError("CBP requires a plain MLP, SGD and a supported activation")
        net = []
        for layer in model.linears[:-1]:
            net.extend((layer, model.act))
        net.append(model.linears[-1])
        self.gnt = GnT(net, "relu", optimizer, device=model.linears[0].weight.device,
                       decay_rate=0.99, maturity_threshold=settings.get("maturity", 100),
                       replacement_rate=settings.get("rate", 1e-4),
                       util_type="adaptable_contribution", accumulate=True)
        if not 0 < self.gnt.replacement_rate <= 1 or self.gnt.maturity_threshold < 0:
            raise ValueError("invalid CBP rate or maturity")

    @torch.no_grad()
    def step(self, posts):
        # The reference performs its test and generation after the SGD update.
        indices, counts = self.gnt.test_features([p.detach() for p in posts])
        self.gnt.gen_new_features(indices, counts)
        self.gnt.update_optim_params(indices, counts)
        return indices

    def state_dict(self):
        names = ("ages", "util", "bias_corrected_util", "mean_feature_act",
                 "accumulated_num_features_to_replace")
        return {key: getattr(self.gnt, key) for key in names}

    def load_state_dict(self, state):
        for key in self.state_dict():
            values = state[key]
            setattr(self.gnt, key, [v.to(self.gnt.device) if torch.is_tensor(v) else v
                                    for v in values])
