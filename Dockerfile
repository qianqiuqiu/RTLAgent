# 一键复现环境：EDA 工具链 + Python 依赖 + VerilogEval 数据
#   docker build -t rtlagent .
#   docker run --rm -it -e DASHSCOPE_API_KEY=sk-xxx rtlagent uv run rtlagent eval --mode single --tasks Prob030 Prob045 --name smoke
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        iverilog verilator yosys git curl unzip ca-certificates python3 \
    && rm -rf /var/lib/apt/lists/*

# sv2v：把 SystemVerilog 转成 Verilog-2005，弥补 yosys 的 SV 支持
ARG SV2V_VERSION=v0.0.13
RUN curl -fsSL -o /tmp/sv2v.zip https://github.com/zachjs/sv2v/releases/download/${SV2V_VERSION}/sv2v-Linux.zip \
    && unzip -q /tmp/sv2v.zip -d /tmp && install /tmp/sv2v-Linux/sv2v /usr/local/bin/sv2v && rm -rf /tmp/sv2v*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src
RUN uv sync --frozen
COPY scripts ./scripts
COPY tests ./tests
RUN ./scripts/fetch_verilog_eval.sh

CMD ["uv", "run", "rtlagent", "doctor"]
