# NanoLLM development rules

1. Implement only the phase explicitly requested by the owner.
2. Explain architectural decisions, the problem each solves and its trade-offs.
3. Document important tensor dimensions and the meaning of each axis.
4. Write clean, modular Python with focused responsibilities.
5. Build from PyTorch primitives. Avoid pretrained models and complete built-in transformer modules.
6. Write automated correctness tests for each implemented component.
7. Preserve reproducibility with explicit configurations, recorded seeds and environment information.
8. Never fabricate training metrics or benchmark results. Label hypotheses and recommendations clearly.
9. Avoid unnecessary dependencies. Explain any dependency you add.
10. Maintain all project documentation as the code and evidence change.
11. Never commit secrets, raw datasets or large checkpoints.
12. Obtain explicit permission before proceeding to another phase.
