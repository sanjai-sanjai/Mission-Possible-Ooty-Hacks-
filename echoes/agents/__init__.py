"""The twelve ECHOES agents. Each one does real computation with real models, algorithms or data services; none of
them is a language model, and no language model replaces the trained recognisers."""

AGENTS = [
    dict(id=1, key="data_acquisition", module="echoes.agents.data", cls="AcquisitionAgent",
         role="licence-aware, rate-limited, resumable acquisition with checksums and provenance"),
    dict(id=2, key="data_quality", module="echoes.agents.data", cls="DataQualityAgent",
         role="format sniffing, decode/corruption checks, duplicates, metadata validation"),
    dict(id=3, key="acoustic_intelligence", module="echoes.agents.acoustic", cls="AcousticAgent",
         role="Perch 2 windows, biological activity, environmental sound, multi-label species, events, spectrogram"),
    dict(id=4, key="visual_intelligence", module="echoes.agents.visual", cls="VisualAgent",
         role="quality, animal/person/vehicle detection, per-animal BioCLIP species recognition, empty-frame model, privacy blur"),
    dict(id=5, key="ecological_intelligence", module="echoes.agents.reasoning", cls="EcologicalAgent",
         role="WorldClim/elevation covariates, species distribution models, plausibility components, candidates"),
    dict(id=6, key="multimodal_fusion", module="echoes.agents.reasoning", cls="FusionAgent",
         role="coverage-aware reliability-weighted fusion with ecological prior and conflict handling"),
    dict(id=7, key="novelty_detection", module="echoes.agents.reasoning", cls="NoveltyAgent",
         role="validated open-set scores and the fitted four-way decision policy"),
    dict(id=8, key="pattern_discovery", module="echoes.agents.discovery", cls="DiscoveryAgent",
         role="clustering of unfamiliar observations, stability, artefact indicators, stable cluster IDs"),
    dict(id=9, key="explainability", module="echoes.agents.explain", cls="ExplainabilityAgent",
         role="narration generated only from model outputs, with caveats"),
    dict(id=10, key="scientific_investigation", module="echoes.agents.investigation", cls="InvestigationAgent",
         role="transparent heuristic investigation priority with factors and reasons"),
    dict(id=11, key="continuous_learning", module="echoes.agents.learning", cls="ContinuousLearningAgent",
         role="expert feedback, approval, drift tests, champion-challenger retraining, promotion and rollback"),
    dict(id=12, key="system_orchestration", module="echoes.agents.orchestrator", cls="Orchestrator",
         role="parallel agent execution with timeouts, failure isolation, traces and persistence"),
]
