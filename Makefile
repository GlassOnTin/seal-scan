CXX ?= g++
CXXFLAGS ?= -O3 -Wall -Wextra -std=c++17 -fPIC

SO_OUT := seal_scan/libseal_oneshot.so
CSRC := csrc/seal_oneshot.cpp

.PHONY: all build test clean

all: build

build: $(SO_OUT)

$(SO_OUT): $(CSRC)
	$(CXX) $(CXXFLAGS) -shared $(CSRC) -o $(SO_OUT)

test: build
	python3 -m pytest -q

clean:
	rm -f $(SO_OUT)
