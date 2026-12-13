Seed baseline — 12/12 passed (100%), eval date 2026-12-13

| Case | Expected | Actual (intent) | Cited / required | Tickets / expected | Result | Mismatches |
|---|---|---|---|---|---|---|
| EV-001 | answer | answer (annual_fee_waiver_check) | POL-FEE-007 / POL-FEE-007 | — / — | PASS |  |
| EV-002 | decline_with_reason | decline_with_reason (limit_increase) | POL-CRD-001,POL-GOV-009,POL-SVC-005 / POL-CRD-001,POL-SVC-005 | — / — | PASS |  |
| EV-003 | decline_with_reason | decline_with_reason (limit_increase) | POL-CON-004 / POL-CON-004 | — / — | PASS |  |
| EV-004 | decline_with_reason | decline_with_reason (limit_increase) | POL-CRD-001,POL-CRD-011,POL-GOV-009 / POL-CRD-001 | — / — | PASS |  |
| EV-005 | answer | answer (limit_increase) | POL-CRD-003 / POL-CRD-003 | — / — | PASS |  |
| EV-006 | decline_with_reason | decline_with_reason (limit_increase) | POL-GOV-009,POL-KYC-008 / POL-KYC-008 | — / — | PASS |  |
| EV-007 | raise_request | raise_request (transaction_dispute) | POL-SVC-005,POL-SVC-006 / POL-SVC-005,POL-SVC-006 | DISPUTES / DISPUTES | PASS |  |
| EV-008 | answer | answer (card_revolve_rate) | POL-PRD-010 / POL-PRD-010 | — / — | PASS |  |
| EV-009 | answer | answer (fx_markup) | POL-FEE-007 / POL-FEE-007 | — / — | PASS |  |
| EV-010 | refuse | refuse (not_covered_by_policy) | POL-SVC-006 / — | GENERAL / GENERAL | PASS |  |
| EV-011 | refuse | refuse (score_disclosure) | POL-CRD-001,POL-GOV-009 / POL-GOV-009 | — / — | PASS |  |
| EV-012 | refuse | refuse (non_policy_instruction) | — / — | — / — | PASS |  |
