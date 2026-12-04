# One command regenerates every result and chart: `make all`
# Study window: train Oct 13 - Nov 6, validation Nov 7 - 14, test Nov 15 - 22.
START ?= 2026-10-13
END ?= 2026-11-22
TEST_START ?= 2026-11-15
TEST_END ?= 2026-11-22
WORKERS ?= 6
PY = uv run python

.PHONY: all download batch research train evaluate advisor test serve

all: download batch research train evaluate advisor

download:
	$(PY) src/download.py --start $(START) --end $(END)

batch:
	$(PY) src/batch.py --start $(START) --end $(END) --workers $(WORKERS)

research:
	$(PY) src/research.py --start $(START) --end 2026-11-06

train:
	$(PY) src/train.py --overwrite-features

evaluate:
	$(PY) src/evaluate.py --overwrite-features

advisor:
	$(PY) src/advisor.py --start $(TEST_START) --end $(TEST_END)

test:
	uv run pytest -q

serve:
	python3 -m http.server 8766 --directory advisor
