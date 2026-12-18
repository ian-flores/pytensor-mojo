# pytensor-mojo in a Linux container, for machines the Mojo compiler does not run on directly:
# Intel Macs, Windows, and Linux with glibc older than 2.34. Debian 12 has glibc 2.36.
#
#   docker build -t pytensor-mojo .                   # the release from PyPI
#   docker build -t pytensor-mojo --target local .    # built from this checkout
#   docker run --rm -v "$PWD:/work" pytensor-mojo python my_model.py
#
# Guide: https://ian-flores.github.io/pytensor-mojo/platforms/
ARG PYTHON=3.13

FROM python:${PYTHON}-slim-bookworm AS base
# g++ for PyTensor's C code, gcc and libc6-dev for Mojo to link each compiled model
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc g++ libc6-dev \
    && rm -rf /var/lib/apt/lists/*
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_ROOT_USER_ACTION=ignore
WORKDIR /work

# The wheel built from this checkout (Rust from the official image builds mojo-nuts).
FROM base AS wheel
COPY --from=rust:1-slim-bookworm /usr/local/cargo /usr/local/cargo
COPY --from=rust:1-slim-bookworm /usr/local/rustup /usr/local/rustup
ENV CARGO_HOME=/usr/local/cargo RUSTUP_HOME=/usr/local/rustup PATH=/usr/local/cargo/bin:$PATH
COPY . /src
RUN pip wheel --no-deps -w /dist /src

FROM base AS local
COPY --from=wheel /dist /dist
RUN pip install /dist/*.whl && rm -rf /dist

# Last, so a plain `docker build` gives this one. VERSION pins a release, e.g. 0.2.0.
FROM base AS pypi
ARG VERSION=
RUN pip install "pytensor-mojo${VERSION:+==$VERSION}"
