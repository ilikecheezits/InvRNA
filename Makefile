# Reproduce the paper, in order, with one command per stage.
#
#   make check          invariants + comparator availability   (~1 min, CPU)
#   make pilot          small end-to-end rehearsal             (~20 min, CPU)
#   make campaign       print the Slurm commands to submit
#   make analysis       verify, compare, crossover, tables, figures  (CPU)
#   make paper          build the PDF from the generated numbers
#   make all            check -> analysis -> paper
#
# Everything downstream of `verify` refuses to run if re-verification fails,
# so a figure can never be built from solutions that do not re-fold.
#
# PY overrides the interpreter: `make analysis PY=~/.conda/envs/rnagfn/bin/python`

PY      ?= python
OUT     ?= results
CSV     ?= csv
FIGS    ?= figures
TEX     ?= paper/generated
SECONDS ?= 600
SEEDS   ?= 0 1 2 3 4
REF     ?= SAMFEO (Zhou et al. 2023)

.PHONY: all check pilot campaign verify compare crossover tables figures \
        analysis paper clean-generated

all: check analysis paper

check:
	$(PY) run.py smoke
	@$(PY) -c "import samfeo; print(samfeo.available()[1])"
	@$(PY) -c "import learna; print(learna.available()[1])"

pilot:
	bash benchmark/pilot.sh

campaign:
	@echo "Grid size:"
	@$(PY) run.py budget --list --seeds $(SEEDS) --seconds $(SECONDS) --max-length 200
	@echo
	@echo "Submit with:"
	@echo "  sbatch -J invrna-budget --array=0-<N> gpu.sbatch budget \\"
	@echo "         --seconds $(SECONDS) --seeds $(SEEDS) --max-length 200"
	@echo "  sbatch -J invrna-eterna --array=0-9 cpu.sbatch eterna \\"
	@echo "         --method gflownet_training --seconds 120"
	@echo "  sbatch -J invrna-hit --array=0-7 cpu.sbatch hitrate --n-samples 20000"
	@echo
	@echo "hitrate is the INDEPENDENT difficulty estimate the crossover test"
	@echo "needs; it must not be skipped and must not be read off the budget runs."

# Nothing is plotted or tabulated from solutions that have not re-folded.
verify:
	$(PY) run.py verify --out $(OUT)

compare: verify
	$(PY) run.py compare --out $(OUT) --reference "$(REF)"

crossover: verify
	-$(PY) run.py crossover --out $(OUT)

tables: verify
	$(PY) run.py tables --out $(OUT) --tex $(TEX) --reference "$(REF)"

figures: verify
	$(PY) run.py export --out $(OUT) --csv $(CSV)
	$(PY) run.py figures --out $(OUT) --figures $(FIGS)

analysis: compare crossover tables figures
	$(PY) run.py summary --out $(OUT)

paper: tables
	cd paper && pdflatex -interaction=nonstopmode proposal.tex >/dev/null
	cd paper && bibtex proposal >/dev/null 2>&1 || true
	cd paper && pdflatex -interaction=nonstopmode proposal.tex >/dev/null
	cd paper && pdflatex -interaction=nonstopmode proposal.tex
	@echo "paper/proposal.pdf"

clean-generated:
	rm -f $(TEX)/*.tex
