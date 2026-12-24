# BakeLab PyTorch wheel release

`.github/workflows/gitea-cuda-wheel.yml` builds and publishes the PyTorch
CUDA wheel when `trim` advances in BakeLab Gitea. It runs on the
`[self-hosted, linux, x64, bb, cuda]` runner and uses PyTorch's own
`.ci/pytorch/binary_populate_env.sh` and `.ci/wheel/linux/build.sh` wheel
pipeline inside a digest-pinned Arch Linux `base-devel` container. Pacman
installs Clang, GCC, Python 3.14, CUDA 13.5, cuDNN, NCCL, and MAGMA; the resulting
wheel uses the plain `linux_x86_64` platform tag for our internal registry.

The workflow currently publishes one Python 3.14 CUDA 13.5 wheel to the Gitea
PyPI registry at `https://gitea.int.bb.pub/api/packages/BakeLab/pypi/`. It
requests a short-lived Actions OIDC identity for the Gitea Packages audience
and supplies it to `uv publish`; no long-lived upload secret is used. The
Gitea server must grant this repository's workflow permission to publish to
the `BakeLab/pypi` package index.

PyTorch's build script encodes the UTC build date, CUDA variant, and source
commit prefix in the wheel version. The job also retains full source and
submodule SHAs, builder image digest, compiler and CUDA compiler versions,
wheel hashes, Arch package versions, and run ID as a provenance artifact.
Native AOT embedding is disabled for this base wheel, so the job does not build
or publish Triton or other separately maintained components.

The separate `cuda-ci.yml` job builds from source and runs GPU tests on
`[self-hosted, linux, x64, gpu, sm120, on-demand]`. The generic `cuda` pool
includes GPUs below the trim build's minimum compute capability of 10.0.
CI checks every visible GPU before checkout and passes the detected
capabilities to the build through `TORCH_CUDA_ARCH_LIST`.

The fork keeps portable source checks and BakeLab CUDA CI. It removes the
upstream S3 and nightly release workflows and hardware paths without a
BakeLab runner.
