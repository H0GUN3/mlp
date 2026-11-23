"""Frozen frequency/channel backbone with a direct temporal student decoder."""

from types import MethodType, SimpleNamespace

from shared import c_Attention, torch
from runtime import attention_without_aux
from ts_benchmark.baselines.catch.layers.RevIN import RevIN
from ts_benchmark.baselines.catch.layers.channel_mask import channel_mask_generator
from ts_benchmark.baselines.catch.layers.cross_channel_Transformer import c_Transformer


class DirectDecoder(torch.nn.Module):
    center: torch.Tensor
    scale: torch.Tensor

    def __init__(self, input_width, output_width, form):
        super().__init__()
        if form not in ("linear", "residual"):
            raise ValueError(form)
        self.form = form
        self.linear = torch.nn.Linear(input_width, output_width)
        self.linear.requires_grad_(False)
        self.register_buffer("center", torch.zeros(input_width))
        self.register_buffer("scale", torch.ones(input_width))
        self.residual = None
        if form == "residual":
            final = torch.nn.Linear(256, output_width)
            torch.nn.init.zeros_(final.weight)
            torch.nn.init.zeros_(final.bias)
            self.residual = torch.nn.Sequential(
                torch.nn.Linear(input_width, 256), torch.nn.ReLU(),
                torch.nn.Linear(256, 256), torch.nn.ReLU(),
                final,
            )

    def forward(self, latent):
        output = self.linear(latent)
        if self.residual is not None:
            output = output + self.residual((latent - self.center) / self.scale)
        return output


class DirectCATCH(torch.nn.Module):
    """Evaluation-only replacement; no original spectral training outputs."""

    def __init__(self, config, decoder):
        super().__init__()
        if config.individual:
            raise ValueError("Only the pinned shared-head configuration is supported.")
        self.config = config
        self.revin_layer = RevIN(config.c_in, affine=config.affine, subtract_last=config.subtract_last)
        self.mask_generator = channel_mask_generator(config.patch_size, config.c_in)
        self.embedding = torch.nn.Sequential(
            torch.nn.Linear(2 * config.patch_size, config.cf_dim), torch.nn.Dropout(config.dropout)
        )
        self.transformer = c_Transformer(
            config.cf_dim, config.e_layers, config.n_heads, config.head_dim, config.d_ff,
            config.dropout, regular_lambda=config.regular_lambda, temperature=config.temperature,
        )
        self.decoder = decoder
        for module in self.transformer.modules():
            if isinstance(module, c_Attention):
                module.forward = MethodType(attention_without_aux, module)

    def forward(self, values):
        if self.training:
            raise RuntimeError("Fit the decoder on teacher latents; DirectCATCH is inference-only.")
        batch, length, channels = values.shape
        if length != self.config.seq_len or channels != self.config.c_in:
            raise ValueError("Input shape does not match the frozen recipe.")
        spectrum = torch.fft.fft(self.revin_layer(values, "norm").permute(0, 2, 1))
        real = spectrum.real.unfold(-1, self.config.patch_size, self.config.patch_stride).permute(0, 2, 1, 3)
        imag = spectrum.imag.unfold(-1, self.config.patch_size, self.config.patch_stride).permute(0, 2, 1, 3)
        patches = real.shape[1]
        real = real.reshape(batch * patches, channels, self.config.patch_size)
        imag = imag.reshape(batch * patches, channels, self.config.patch_size)
        joined = torch.cat((real, imag), -1)
        mask = self.mask_generator(joined)
        hidden, _, _ = self.transformer(self.embedding(joined), mask)
        hidden = hidden.reshape(batch, patches, channels, -1).permute(0, 2, 1, 3).flatten(-2)
        normalized = self.decoder(hidden).transpose(1, 2)
        return self.revin_layer(normalized, "denorm"), None, None


def backbone_state(core):
    modules = {
        "revin_layer": core.revin_layer,
        "mask_generator": core.mask_generator,
        "embedding": core.frequency_transformer.to_patch_embedding,
        "transformer": core.frequency_transformer.transformer,
    }
    return {
        name: {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}
        for name, module in modules.items()
    }


def assemble(context, decoder):
    model = DirectCATCH(SimpleNamespace(**context["config"]), decoder)
    for name, state in context["backbone"].items():
        getattr(model, name).load_state_dict(state)
    return model.eval()
