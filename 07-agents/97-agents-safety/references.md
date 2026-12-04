# Primary references

Consulted December 3, 2026. The first three pages explicitly describe the
**2025** OWASP taxonomy; this study does not label them a 2026 ranking.

- [OWASP LLM01:2025 — Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/): direct/indirect injection and mitigation boundaries. Used for terminology, not evidence that this gateway prevents arbitrary injection.
- [OWASP LLM02:2025 — Sensitive Information Disclosure](https://genai.owasp.org/llmrisk/llm022025-sensitive-information-disclosure/): sensitive information extends beyond personal identifiers; access controls and sanitization address different parts of the data path.
- [OWASP LLM06:2025 — Excessive Agency](https://genai.owasp.org/llmrisk/llm062025-excessive-agency/): excessive functionality, permissions and autonomy; useful when selecting tools and review requirements.
- [OWASP Authorization Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Authorization_Cheat_Sheet.html): least privilege, deny by default and validation on every request.
- [OWASP Logging Cheat Sheet](https://cheatsheetseries.owasp.org/cheatsheets/Logging_Cheat_Sheet.html): sensitive data exclusions, event attributes and log protection. The example's minimal audit list is not a complete implementation of this guidance.

All executable records, text, identities and detector labels are synthetic and
defined in source. There is no downloaded dataset, empirical security benchmark
or claim of legal compliance. The [executed diagnostics](experiments.md) state
the scope of the local evidence separately from these references.
