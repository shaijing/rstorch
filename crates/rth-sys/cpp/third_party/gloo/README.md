These Gloo headers are from PyTorch 2.13's pinned Gloo revision
`bcd1672ee07538123ea8f4fac76832efc58fb8ef`. The wheel exposes the
ProcessGroupGloo C++ header but omits the Gloo headers it includes.
The implementation is linked from LibTorch.

[Upstream Gloo](https://github.com/pytorch/gloo/tree/bcd1672ee07538123ea8f4fac76832efc58fb8ef)
