# Single-stage Docker image built on top of a CoppeliaSim container image.
# Uses the community image by default; override with any local image built from
# https://github.com/CoppeliaRobotics/docker-image-coppeliasim via:
#   docker build --build-arg COPPELIASIM_BASE_IMAGE=<your-coppeliasim-image> -t robo-arm-coppelia .
ARG COPPELIASIM_BASE_IMAGE=murilomarinho/coppeliasim:latest
FROM ${COPPELIASIM_BASE_IMAGE}

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LIBGL_ALWAYS_SOFTWARE=1 \
    ROBOARM_SIM_BACKEND=coppeliasim \
    ROBOARM_COPPELIA_ENGINE=mujoco \
    ROBOARM_COPPELIA_HOST=127.0.0.1 \
    ROBOARM_COPPELIA_PORT=23000 \
    ROBOARM_COPPELIA_LAB=dual_arm_handoff_lab

USER root
WORKDIR /app

# Ensure headless Xvfb + Qt/GL runtime libs and python3-pip are available.
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-pip python3-venv \
      xvfb libgl1 libglu1-mesa \
      libxkbcommon-x11-0 libxcb-cursor0 libxcb-xinerama0 \
      libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
      libxcb-render-util0 libxcb-shape0 \
    && rm -rf /var/lib/apt/lists/*

# Install CoppeliaSim Python client + numpy (no PyBullet required).
COPY requirements-common.txt requirements-coppelia.txt ./
RUN python3 -m pip install --no-cache-dir --break-system-packages -r requirements-coppelia.txt \
    || python3 -m pip install --no-cache-dir -r requirements-coppelia.txt

COPY . /app
RUN chmod +x /app/docker/entrypoint.sh /app/scripts/install_wheelhouse.sh

EXPOSE 23000

ENTRYPOINT ["/app/docker/entrypoint.sh"]
CMD ["serve"]
