CC ?= gcc
CFLAGS ?= -O3 -march=native

all: bin/honeycomb_md_glauber bin/pyrochlore_111_glauber bin/honeycomb_md_nfold bin/pyrochlore_111_nfold bin/tiafm_nfold bin/square_ice_nfold bin/honeycomb_md_ramp bin/monomer_walk

bin/%: src/%.c src/rng.h src/multitau.h
	@mkdir -p bin
	$(CC) $(CFLAGS) -o $@ $< -lm

test: all
	python3 -m pytest -q tests

clean:
	rm -f bin/*

.PHONY: all test clean
