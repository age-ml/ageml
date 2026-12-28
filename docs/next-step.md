# Next development slice: S8, search strategies

S1-S7 of the [complete roadmap](reimplementation-plan.md) are in place. S8 adds random and
TPE search behind one ask/tell contract, which makes numeric ranges usable; today `grid`
rejects them.

Left open by S7: the Gemini adapter follows Google's documentation but has never met the real
service, and natural-language explanations of finished runs are not implemented.
