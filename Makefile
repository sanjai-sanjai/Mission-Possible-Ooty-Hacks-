# ECHOES — Beyond the Canopy. Every target calls the same CLI: python -m echoes <command> --profile $(PROFILE).
# Windows without make: use .\make.ps1 <target> (same targets).
PY      ?= python
PROFILE ?= hackathon
ECHO    = $(PY) -m echoes
P       = --profile $(PROFILE)

.PHONY: help setup data-discover data-download data-validate preprocess create-splits embed train-audio train-vision \
        train-vision-activity train-ecology train-self-supervised train-fusion fit-open-set calibrate evaluate benchmark \
        discover-patterns seed refresh-demo build-trends dataset-report registry-docs test run stop all train ghost ghost-check docker-build docker-up docker-down

help:
	@echo "setup | data-discover data-download data-validate preprocess create-splits embed |"
	@echo "train-audio train-vision train-vision-activity train-ecology train-self-supervised train-fusion |"
	@echo "fit-open-set calibrate evaluate benchmark discover-patterns seed registry-docs | test run stop | all"
	@echo "ghost ghost-check (PS2 bonus mission: Ghost Lens, offline, about 30 s)"
	@echo "PROFILE=smoke|local|hackathon|research (default hackathon; smoke/local metrics are never final)"

setup:
	$(PY) scripts/setup.py --dev

data-discover:          ; $(ECHO) data-discover $(P)
data-download:          ; $(ECHO) data-download $(P)
data-validate:          ; $(ECHO) data-validate $(P)
preprocess:             ; $(ECHO) preprocess $(P)
create-splits:          ; $(ECHO) create-splits $(P)
embed:                  ; $(ECHO) embed $(P)
train-audio:            ; $(ECHO) train-audio $(P)
train-vision:           ; $(ECHO) train-vision $(P)
train-vision-activity:  ; $(ECHO) train-vision-activity $(P)
train-ecology:          ; $(ECHO) train-ecology $(P)
train-self-supervised:  ; $(ECHO) train-self-supervised $(P)
train-fusion:           ; $(ECHO) train-fusion $(P)
fit-open-set:           ; $(ECHO) fit-open-set $(P)
calibrate:              ; $(ECHO) calibrate $(P)
evaluate:               ; $(ECHO) evaluate $(P)
benchmark:              ; $(ECHO) benchmark $(P)
discover-patterns:      ; $(ECHO) discover-patterns $(P)
seed:                   ; $(ECHO) seed-demo $(P)
refresh-demo:           ; $(ECHO) refresh-demo $(P)
build-trends:           ; $(ECHO) build-trends $(P)
dataset-report:         ; $(ECHO) dataset-report $(P)
registry-docs:          ; $(ECHO) registry-docs $(P)
test:                   ; $(ECHO) test $(P)
run:                    ; $(ECHO) run $(P)
stop:                   ; $(ECHO) stop $(P)
ghost:                  ; $(PY) -m echoes.ghost.run && $(PY) -m echoes.ghost.docs
ghost-check:            ; $(PY) -m echoes.ghost.run --check

train: train-audio train-vision train-vision-activity train-ecology fit-open-set calibrate train-self-supervised train-fusion

all: data-download data-validate preprocess create-splits embed train discover-patterns evaluate benchmark seed registry-docs

docker-build:           ; docker compose -f infrastructure/docker-compose.yml build
docker-up:              ; docker compose -f infrastructure/docker-compose.yml up -d
docker-down:            ; docker compose -f infrastructure/docker-compose.yml down
