FROM python:3.12-slim

# pybullet 3.2.7 publishes no cp312 wheel, so pip builds it from sdist
# and needs a C++ toolchain (same constraint as .github/workflows/ci.yml).
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc g++ make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY pyproject.toml .
COPY src/backend ./src/backend
RUN pip install --no-cache-dir --no-deps .

# RoboArm is a CLI simulation, not an HTTP server: the container runs
# the deterministic offline scripted scenario and then exits.
CMD ["python", "-m", "roboarm.cli", "--scenario", "four_object_clutter", "--seed", "4", "--variation-cm", "2"]
