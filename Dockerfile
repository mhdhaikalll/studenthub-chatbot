FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /srv

# Dependencies first so code edits do not invalidate the pip layer.
# pyproject.toml is the single dependency list: read its pinned runtime
# dependencies plus the `watch` extra (python-socketio, for the watch role) and
# install exactly those. The project itself is not installed (no build backend).
COPY pyproject.toml ./
RUN python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; print(*p['dependencies'], *p['optional-dependencies']['watch'], sep='\n')" > /tmp/requirements.txt \
    && pip install --quiet -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

COPY app ./app
COPY migrations ./migrations

RUN useradd --create-home --uid 10001 chatbot \
    && chown -R chatbot /srv
USER chatbot

EXPOSE 4000

# Build metadata. Declared last: a new commit changes these, and nothing above
# should rebuild because of it.
ARG GIT_SHA=unknown
ARG BUILD_TIME=
ENV GIT_SHA=$GIT_SHA BUILD_TIME=$BUILD_TIME
LABEL org.opencontainers.image.revision=$GIT_SHA

# --factory: importing app.main is side-effect free, so settings fail fast here,
# at process start, instead of at the first request.
CMD ["uvicorn", "app.main:app_factory", "--factory", "--host", "0.0.0.0", "--port", "4000"]

