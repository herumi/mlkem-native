CXX      ?= g++
CXXFLAGS ?= -O2 -Wall -mavx2

TARGETS = nttru_ntt nttru_ntt_avx2 nttru_ntt_avx2_full

.PHONY: all run clean
all: $(TARGETS)

%: %.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

run: all
	@for t in $(TARGETS); do \
		echo "==== ./$$t ===="; \
		./$$t; \
		echo; \
	done

clean:
	rm -f $(TARGETS)
