FROM nemo-rl-support:base
USER root
COPY requirements-notebook.txt /tmp/requirements-notebook.txt
RUN uv venv --python 3.13.14 /opt/tutorial-venv && \
    uv pip install --python /opt/tutorial-venv/bin/python -r /tmp/requirements-notebook.txt && \
    /opt/tutorial-venv/bin/python -m playwright install --with-deps chromium && \
    /opt/tutorial-venv/bin/python -m ipykernel install --prefix=/opt/tutorial-venv --name=support-tutorial --display-name="Support workflow tutorial"
ENV PLAYWRIGHT_BROWSERS_PATH=/root/.cache/ms-playwright
ENV PYTHONPATH=/workspace/tutorial
WORKDIR /workspace/tutorial
CMD ["/opt/tutorial-venv/bin/jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root", "--ServerApp.root_dir=/workspace/tutorial"]
