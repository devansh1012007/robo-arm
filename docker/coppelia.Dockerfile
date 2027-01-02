# Single-stage Docker image pinning Ubuntu 22.04 by immutable digest and
# CoppeliaSim Edu 4.10.0 rev0 (Ubuntu 22.04) by verified SHA-256 checksum.
#
# Build (online PyPI):
#   docker build -f docker/coppelia.Dockerfile -t robo-arm-coppelia:4.10.0 .
# Or via Docker Compose (coppelia profile):
#   docker compose --profile coppelia -f docker/docker-compose.yml up --build
#
# Offline wheelhouse build (BuildKit):
#   Build a local wheelhouse first with:
#     scripts/install_wheelhouse.sh --mode build --backend coppelia --wheelhouse wheelhouse
#   Then pass the wheelhouse directory as a named build context (`--build-context wheelhouse=./wheelhouse`)
#   or bind-mount it at /wheelhouse during build so the RUN step below installs offline.
ARG BASE_IMAGE=ubuntu:22.04@sha256:f8094bc50f643efc04935a4bc01e4050c7e117cfaefc6653c8215aa876f7762f
FROM ${BASE_IMAGE}

# Provenance: official Coppelia Robotics Edu V4.10.0 rev0 (Ubuntu 22.04) archive.
# Matches CoppeliaTableSim's target simulator version (41000, rev 0) and
# coppeliasim-zmqremoteapi-client==2.0.4.
ARG COPPELIASIM_RELEASE=V4_10_0_rev0
ARG COPPELIASIM_ARCHIVE=CoppeliaSim_Edu_V4_10_0_rev0_Ubuntu22_04.tar.xz
ARG COPPELIASIM_URL=https://downloads.coppeliarobotics.com/previousVersions/${COPPELIASIM_RELEASE}/${COPPELIASIM_ARCHIVE}
ARG COPPELIASIM_SHA256=7449f483f7974a664b036da524e2e45aee0753f30b08580533cc482c0d3129c8

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LIBGL_ALWAYS_SOFTWARE=1 \
    COPPELIASIM_ROOT_DIR=/opt/CoppeliaSim_Edu_V4_10_0_rev0_Ubuntu22_04 \
    ROBOARM_COPPELIASIM_ROOT=/opt/CoppeliaSim_Edu_V4_10_0_rev0_Ubuntu22_04 \
    ROBOARM_SIM_BACKEND=coppeliasim \
    ROBOARM_COPPELIA_ENGINE=mujoco \
    ROBOARM_COPPELIA_HOST=127.0.0.1 \
    ROBOARM_COPPELIA_PORT=23000 \
    ROBOARM_COPPELIA_LAB=dual_arm_handoff_lab \
    PATH="/opt/venv/bin:/opt/CoppeliaSim_Edu_V4_10_0_rev0_Ubuntu22_04:${PATH}"

WORKDIR /app

# Install headless Xvfb, Qt/XCB/OpenGL runtime libraries, curl/xz-utils, and Python 3.12
# (requirements-common.txt pins numpy==2.6.0, which requires Python >= 3.12 to match CI).
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates curl xz-utils gnupg software-properties-common \
      xvfb libgl1 libglu1-mesa \
      libx11-6 libxcb1 libxau6 \
      libxkbcommon-x11-0 libxcb-cursor0 libxcb-xinerama0 \
      libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
      libxcb-render-util0 libxcb-shape0 \
      libavcodec58 libavformat58 libswscale5 \
      libraw1394-11 libmpfr6 libusb-1.0-0 \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
      python3.12 python3.12-venv \
    && rm -rf /var/lib/apt/lists/*

# Fetch and cryptographically verify CoppeliaSim Edu 4.10.0 rev0 (Ubuntu 22.04).
RUN curl -fsSL "${COPPELIASIM_URL}" -o "/tmp/${COPPELIASIM_ARCHIVE}" \
    && echo "${COPPELIASIM_SHA256}  /tmp/${COPPELIASIM_ARCHIVE}" | sha256sum -c - \
    && tar -xJf "/tmp/${COPPELIASIM_ARCHIVE}" -C /opt \
    && rm -f "/tmp/${COPPELIASIM_ARCHIVE}"

# Dedicated virtualenv avoids --break-system-packages and surfaces pip errors directly.
RUN python3.12 -m venv /opt/venv

# Install CoppeliaSim Python client + numpy (no PyBullet required).
# Uses POSIX find (compatible with /bin/sh) so offline /wheelhouse installs work
# reliably when a wheelhouse directory is mounted or provided.
COPY requirements-common.txt requirements-coppelia.txt ./
COPY scripts/install_wheelhouse.sh /app/scripts/install_wheelhouse.sh
RUN chmod +x /app/scripts/install_wheelhouse.sh \
    && if [ -d /wheelhouse ] && [ -n "$(find /wheelhouse -maxdepth 1 -type f -name '*.whl' -print -quit)" ]; then \
         /app/scripts/install_wheelhouse.sh --mode install --backend coppelia \
           --wheelhouse /wheelhouse --python /opt/venv/bin/python; \
       else \
         /opt/venv/bin/python -m pip install --no-cache-dir -r requirements-coppelia.txt; \
       fi

# Create non-root runtime user and wire src/backend packages onto sys.path via pyproject.toml.
RUN useradd --create-home --uid 10001 --shell /bin/bash roboarm \
    && mkdir -p /app/artifacts \
    && chown -R roboarm:roboarm /app/artifacts /opt/venv "${COPPELIASIM_ROOT_DIR}"
COPY --chown=roboarm:roboarm . /app
RUN /opt/venv/bin/python -c "import pathlib, site; pathlib.Path(site.getsitepackages()[0], 'roboarm.pth').write_text('/app/src/backend\n', encoding='utf-8')" \
    && chown -R roboarm:roboarm /opt/venv \
    && chmod +x /app/docker/entrypoint.sh

USER roboarm

EXPOSE 23000

ENTRYPOINT ["/app/docker/entrypoint.sh"]
CMD ["serve"]
