# SPDX-License-Identifier: AGPL-3.0-or-later
# If you let others use this image over a network, you must offer them the
# corresponding source (AGPL section 13).

FROM docker.io/library/python:3.12-slim@sha256:191083cdf6c7bda8c76158983163ead5d5cf7b77cf3033e805bb0f5296f51b4b AS builder

ARG SPACY_MODEL=en_core_web_lg
ARG SPACY_MODEL_VERSION=3.8.0
ARG EXTRAS=ui,export

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

WORKDIR /build

RUN pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.15.0+cpu"

COPY . .
RUN pip install ".[${EXTRAS}]" \
 && if [ "$SPACY_MODEL" != "none" ]; then \
        case "${SPACY_MODEL}-${SPACY_MODEL_VERSION}" in \
            en_core_web_lg-3.8.0)  sha=293e9547a655b25499198ab15a525b05b9407a75f10255e405e8c3854329ab63 ;; \
            en_core_web_md-3.8.0)  sha=5e6329fe3fecedb1d1a02c3ea2172ee0fede6cea6e4aefb6a02d832dba78a310 ;; \
            en_core_web_trf-3.8.0) sha=272a31e9d8530d1e075351d30a462d7e80e31da23574f1b274e200f3fff35bf5 ;; \
            *) echo "no pinned hash for ${SPACY_MODEL}-${SPACY_MODEL_VERSION}" >&2; exit 1 ;; \
        esac; \
        pip install "https://github.com/explosion/spacy-models/releases/download/${SPACY_MODEL}-${SPACY_MODEL_VERSION}/${SPACY_MODEL}-${SPACY_MODEL_VERSION}-py3-none-any.whl#sha256=${sha}"; \
    fi

FROM docker.io/library/python:3.12-slim@sha256:191083cdf6c7bda8c76158983163ead5d5cf7b77cf3033e805bb0f5296f51b4b AS runtime

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 \
 && rm -rf /var/lib/apt/lists/*

RUN groupadd --gid 10001 anonymiser \
 && useradd --uid 10001 --gid anonymiser --create-home --shell /usr/sbin/nologin anonymiser

COPY --from=builder /opt/venv /opt/venv

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    HF_HOME=/var/lib/text-anonymiser/hf \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    OLLAMA_BASE_URL=http://host.containers.internal:11434 \
    MAX_UPLOAD_MB=50

WORKDIR /app

# WARNING: DEMO_MOD[E] is a glob on purpose. The DEMO_MODE marker exists only in
# the demo build; this line copies it when present. A plain path would fail the
# build wherever the marker is absent.
COPY streamlit_app.py app_common.py app_catalogues.py app_privacy_figures.py app_results.py app_review.py app_settings.py app_sidebar.py DEMO_MOD[E] ./
COPY pages ./pages
COPY demo ./demo
COPY .streamlit ./.streamlit
COPY LICENSE THIRD_PARTY_LICENSES.md ./

RUN mkdir -p /var/lib/text-anonymiser/hf \
 && chown -R 10001:10001 /var/lib/text-anonymiser

USER 10001:10001
EXPOSE 8501

# WARNING: Build with `podman build --format docker`. The default OCI format
# drops HEALTHCHECK with a warning, and the container then runs without its probe.
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4)"]

ENTRYPOINT ["/bin/sh", "-c", "if [ -n \"$MAX_UPLOAD_MB\" ]; then export STREAMLIT_SERVER_MAX_UPLOAD_SIZE=\"$MAX_UPLOAD_MB\"; fi; exec streamlit run streamlit_app.py --server.address=0.0.0.0 --server.port=8501 --browser.gatherUsageStats=false"]
