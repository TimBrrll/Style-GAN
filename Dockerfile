FROM python:3.9.18
ARG POETRY_EXTRA_ARGS=""
ARG POETRY_VERSION=1.5.1

ENV PYTHONUNBUFFERED=1

WORKDIR /project

# get latest poetry and install it locally.
RUN ["/bin/bash", "-c", "set -o pipefail && curl -sSL https://install.python-poetry.org | POETRY_VERSION=${POETRY_VERSION} python3 -"]
ENV PATH="/root/.poetry/bin:/root/.local/bin:${PATH}"

RUN curl -sSL https://install.python-poetry.org | python -

RUN apt-get update && apt-get install -y \
    build-essential \
    python3-dev

# do not create virtualenv for better caching
# the layer and install everything to system python
RUN poetry config virtualenvs.create false

COPY poetry.lock /project
COPY pyproject.toml /project

# the following two calls of poetry install are separated
# to avoid OOM problems when snapshotting the filesystem
# when building the image in CI/CD pipeline with kaniko
RUN poetry install --no-root $POETRY_EXTRA_ARGS 

COPY ./backend /project/backend
COPY ./README.md /project

# Just install current project. Dependencies had been installed with poetry.
RUN poetry install --only-root

# RUN apt-get update && apt-get install -y python3.11-dev
# RUN --mount=type=cache,target=/root/.cache apt-get install -y --no-install-recommends python3-pip
# RUN --mount=type=cache,target=/root/.cache pip3 install tensorflow
# RUN --mount=type=cache,target=/root/.cache pip3 install tensorflow-addons==0.22.0

EXPOSE 3000

COPY docker/backend/run.sh /project/run.sh
RUN chmod +x /project/run.sh

CMD ["/project/run.sh"]