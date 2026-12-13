# SPOTS (ICRA 2024): Stable Placement of Objects with Reasoning in
# Semi-Autonomous Teleoperation Systems -- headless replication image.
#
# Runs the simulation-driven physical stability check of the paper
# (MuJoCo 2.3.7 + Ray, UR5e + white dish-rack scene) on CPU, builds the
# physical score map (KDE) from the result and from the bundled upstream
# feasibility data, combines it with an offline stand-in for the LLM
# reasoning step (no OpenAI key is used or needed), and re-simulates the
# chosen placement.  Ends with "[demo] RESULT: PASS|FAIL".
#
# Build:
#   docker build -t osrr/joonhyung-lee__spots:demo .
# Run (CPU only, GPU hidden):
#   docker run --rm --name osrr_spots --shm-size=2g \
#     -e NVIDIA_VISIBLE_DEVICES=void osrr/joonhyung-lee__spots:demo
# Options (environment variables):
#   SPOTS_WORKERS=8      number of Ray actors (MuJoCo environments)
#   SPOTS_OUT=<dir>      where to write the .npy results (default: a temp dir)
#   SPOTS_SEED=0         numpy seed used by the demo driver
FROM python:3.10-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        xvfb xauth libgl1 libglx-mesa0 libgl1-mesa-dri libegl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Versions of the paper's era (notebooks print MuJoCo 2.3.7, openai 0.27.8).
RUN pip install \
        numpy==1.24.4 scipy==1.10.1 matplotlib==3.7.2 \
        mujoco==2.3.7 mujoco-python-viewer==0.1.3 glfw==2.6.2 \
        "ray==2.6.3" opencv-python-headless==4.8.0.76 \
        shapely==2.0.1 ipython==8.14.0 pyvista==0.41.1

COPY . /opt/spots
# utils/mujoco_parser_w_ray.py does "from utils import MUJOCO_PARSER_ROOT_DIR",
# but upstream utils/__init__.py has that definition commented out: enable it
# in the image copy only (the tracked file is not modified).
RUN sed -i -e 's/^# import os$/import os/' \
           -e 's/^# MUJOCO_PARSER_ROOT_DIR = /MUJOCO_PARSER_ROOT_DIR = /' \
           /opt/spots/utils/__init__.py \
    && useradd -m -u 1000 spots

USER spots
WORKDIR /opt/spots
ENV PYTHONPATH=/opt/spots
ENTRYPOINT ["/opt/spots/docker/demo/entrypoint.sh"]
CMD ["python3", "/opt/spots/docker/demo/run_demo.py"]
