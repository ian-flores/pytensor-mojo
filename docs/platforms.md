# Supported platforms

pytensor-mojo compiles each model with the Mojo compiler on your own machine, so it runs
where Modular ships that compiler:

| Operating system | Processor | Notes |
|---|---|---|
| macOS 13 or later | Apple silicon (M1 or later) | with an arm64 Python (see below) |
| Linux with glibc 2.34 or later | x86-64 or ARM64 | Ubuntu 22.04, Debian 12, Fedora 35, RHEL 9, Amazon Linux 2023 and newer |

On these, `pip install pytensor-mojo` installs a ready-built wheel ([Get started](getting-started.md)).

Everywhere else, `pip` cannot install it directly. If it tries to build from source, it stops
straight away with a message that starts:

```text
pytensor-mojo needs macOS on Apple silicon (arm64) or Linux x86-64/arm64 with glibc 2.34
or newer, because it runs the Mojo compiler, which Modular only ships for those platforms.
```

followed by what it found on your machine. That covers Intel Macs, Windows, Linux with musl
(Alpine) and Linux with an older glibc (Ubuntu 20.04, Debian 11, RHEL 8, Amazon Linux 2).
Use Docker on those, as described below.

!!! note "Apple silicon Mac, but an Intel Python"
    An x86-64 Python on an Apple silicon Mac runs under Rosetta, and the message says so.
    The Mac itself is supported: install a native arm64 Python (from python.org, Homebrew
    in `/opt/homebrew`, or `uv python install`) and run `pip` with that. Check with
    `python -c "import platform; print(platform.machine())"`, which should print `arm64`.

## Intel Mac, Windows, older Linux: use Docker

The repository has a `Dockerfile` that sets up Debian 12 with Python, the C compilers Mojo
and PyTensor need, and pytensor-mojo. You need Docker:

- **Intel Mac**: [Docker Desktop](https://www.docker.com/products/docker-desktop/) or
  [OrbStack](https://orbstack.dev). The image is `linux/amd64`, which runs natively on an
  Intel Mac, with no emulation.
- **Windows**: Docker Desktop with the WSL 2 backend. Alternatively, skip Docker: inside
  WSL 2 with Ubuntu 22.04 or newer, `pip install pytensor-mojo` works as on any Linux
  machine.
- **Older Linux**: Docker Engine or Podman.

Build the image once (a few minutes; it downloads PyMC and the Mojo compiler):

```bash
docker build -t pytensor-mojo https://github.com/ian-flores/pytensor-mojo.git
```

Check that it works by sampling a small model:

```bash
docker run --rm pytensor-mojo python -c "
import numpy as np, pymc as pm
from pytensor_mojo.sample import sample
y = np.random.default_rng(0).normal(1.0, 2.0, size=100)
with pm.Model() as model:
    mu = pm.Normal('mu', 0, 10)
    sigma = pm.HalfNormal('sigma', 5)
    pm.Normal('y', mu, sigma, observed=y)
idata = sample(model, chains=2, tune=500, draws=500, random_seed=1)
print(idata['posterior']['mu'].mean().item())
"
```

It prints a posterior mean close to 1.

To run your own scripts, mount the current folder into the container (it starts in `/work`):

```bash
docker run --rm -v "$PWD:/work" pytensor-mojo python my_model.py
```

In Windows PowerShell, write `${PWD}` instead of `$PWD`.

Each new container compiles your model again, which takes a few seconds. To keep compiled
models between runs, give the cache a volume:

```bash
docker run --rm -v "$PWD:/work" -v pytensor-mojo-cache:/root/.cache pytensor-mojo python my_model.py
```

### Variations

| You want | Command |
|---|---|
| a specific release | `docker build --build-arg VERSION=0.2.0 -t pytensor-mojo ...` |
| another Python (3.12 to 3.14) | `docker build --build-arg PYTHON=3.12 -t pytensor-mojo ...` |
| the code in your clone, not the PyPI release | from the clone: `docker build --target local -t pytensor-mojo .` (builds the sampler with Rust inside the image, no Rust needed on your machine) |

The GPU path (`device="gpu"`) is not set up in this image.
