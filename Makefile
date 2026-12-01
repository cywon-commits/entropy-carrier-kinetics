CC ?= gcc
CFLAGS ?= -O3 -march=native

all: bin/honeycomb_md_glauber bin/pyrochlore_111_glauber

bin/%: src/%.c
	@mkdir -p bin
	$(CC) $(CFLAGS) -o $@ $< -lm

test: all
	python3 -m pytest -q tests

clean:
	rm -f bin/*

.PHONY: all test clean
