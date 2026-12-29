FROM ubuntu:24.04 AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends libmlir-19 mlir-19-tools \
    && rm -rf /var/lib/apt/lists/*

FROM runtime AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ llvm-19-dev libmlir-19-dev && rm -rf /var/lib/apt/lists/*
COPY oracle.cpp /src/oracle.cpp
RUN g++ -std=c++17 -O2 -I/usr/lib/llvm-19/include /src/oracle.cpp \
    -L/usr/lib/llvm-19/lib -Wl,-rpath,/usr/lib/llvm-19/lib \
    -lMLIR -lLLVM-19 -o /oracle

FROM runtime
COPY --from=build /oracle /usr/local/bin/oracle
USER 65534:65534
ENTRYPOINT ["/usr/local/bin/oracle"]
