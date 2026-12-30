# Built by scripts/worker_image.py, whose context holds only the installed runtime packages.
ARG BASE=docker.io/library/python:3.12-slim
FROM ${BASE}
COPY site /opt/ageml
RUN ["python3", "-c", "import pathlib, site; d = pathlib.Path(site.getsitepackages()[0]); d.mkdir(parents=True, exist_ok=True); (d / 'ageml.pth').write_text('/opt/ageml')"]
RUN ["python3", "-m", "compileall", "-q", "/opt/ageml"]
RUN ["python3", "-I", "-c", "import ageml.execution.worker, sklearn.pipeline"]
