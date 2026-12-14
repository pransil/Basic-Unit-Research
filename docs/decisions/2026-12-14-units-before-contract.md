# Build the new units before the contract and router fixes

**Decided by the user on 2026-12-14**, on a decision card in the project chat (relayed to this session by the project
coordinator, not seen here first-hand). This reverses question 2 of `2026-12-13-unit-catalog-direction.md` ("contract and
router first"). SPEC.md is unchanged.

- Build the six units of the catalog's build order first: lookup table on symbols, decay bank, change detector,
  counting model, hazard unit, cue-effect pairer. Test each on a probe world where it should win.
- Since the contract was not built first, every new unit already returns a mean and a variance per channel
  (`basic_units/units/predict.py`), and the experiments score bits next to squared error. That is a light form of the
  contract, so the router work can start from it.
- NumPy first, as allowed by question 4; PyTorch when needed.
- After building them, run many tests and experiments (the user's words: "Then run lots of tests").
