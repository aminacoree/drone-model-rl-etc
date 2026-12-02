FROM docker.io/nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04
RUN apt-get update && apt-get install -y python3 python3-venv curl ca-certificates git unzip p7zip-full && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.9.5 /uv /uvx /usr/local/bin/
WORKDIR /work
ENV UV_PROJECT_ENVIRONMENT=/opt/trail-venv UV_LINK_MODE=copy
COPY pyproject.toml /work/
RUN uv sync --python 3.12
EXPOSE 8888
CMD ["/opt/trail-venv/bin/jupyter", "lab", "--ip=0.0.0.0", "--no-browser", "--allow-root"]
