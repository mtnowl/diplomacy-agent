# The policy service (compose.yml's `policy`): Meta's no-press Diplodocus policy network on CPU, behind
# policy/server.py. Built from facebookresearch/diplomacy_cicero, but only the parts the policy network needs: the
# dipcc engine, the model code and three checkpoints (about 300 MB). No ParlAI, no dialogue models, no GPU.
#
# The model files are licensed CC-BY-NC 4.0 (non-commercial use), separately from the code (MIT); see
# https://github.com/facebookresearch/diplomacy_cicero#license-for-model-weights.
#
# POLICY_MODEL picks the checkpoint: the default, diplodocus_high_rl_policy.ckpt (Diplodocus: reinforcement
# learning regularised towards human play), or no_press_human_imitation_policy.ckpt (imitation of human games).
FROM python:3.8-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake libgoogle-glog-dev git wget gnupg ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --no-cache-dir torch==1.7.1+cpu -f https://download.pytorch.org/whl/torch_stable.html \
    && pip install --no-cache-dir \
        numpy==1.20.3 pybind11==2.6.2 protobuf==3.19.1 mypy-protobuf==2.10 grpcio-tools==1.43.0 \
        submitit==1.4.1 joblib==1.1.0 tqdm==4.62.1 attrs==20.2.0 dacite==1.6.0 tabulate==0.8.9 psutil==5.9.0 \
        termcolor==1.1.0 typer==0.4.1 flask==1.1.4 markupsafe==2.0.1

ARG CICERO_COMMIT=e85afeddb34f5b7c1ea0827203b425a0f7e68ead
RUN git clone https://github.com/facebookresearch/diplomacy_cicero.git /cicero \
    && cd /cicero && git checkout -q ${CICERO_COMMIT} && rm -rf .git
WORKDIR /cicero

RUN pip install --no-cache-dir ./thirdparty/github/fairinternal/postman/nest
# A protoc that matches protobuf 3.19 (heyhi's patcher expects that generator's output)
RUN printf '#!/bin/sh\nexec python -m grpc_tools.protoc -I. "$@"\n' > /usr/local/bin/protoc \
    && chmod +x /usr/local/bin/protoc \
    && protoc conf/*.proto --python_out ./ --mypy_out ./ \
    && python heyhi/bin/patch_protos.py conf/*pb2.py
# dipcc/compile.sh doesn't stop when cmake fails, so check the module really got built
RUN CMAKE_PREFIX_PATH=$(python -m pybind11 --cmakedir) PYDIPCC_OUT_DIR=/cicero/fairdiplomacy SKIP_TESTS=1 \
        bash ./dipcc/compile.sh \
    && python -c "from fairdiplomacy import pydipcc; pydipcc.Game()"

# The model files are published encrypted, with the passphrase in the repository's README
RUN mkdir /models && cd /models \
    && for f in diplodocus_high_rl_policy.ckpt no_press_human_imitation_policy.ckpt; do \
         wget -q "https://dl.fbaipublicfiles.com/diplomacy_cicero/models/$f.gpg" \
         && gpg --batch --quiet --passphrase 'dbEmG*yo@fuWzb79cx_pN7.TRm4cqk' --output "$f" -d "$f.gpg" \
         && rm "$f.gpg"; \
       done

# fairdiplomacy imports parlai only for parlai.utils.logging on the no-press path; a stub stands in for it
COPY stubs /stubs
COPY server.py /server.py
ENV PYTHONPATH=/cicero:/stubs PYTHONUNBUFFERED=1
EXPOSE 8765
CMD ["python", "/server.py"]
