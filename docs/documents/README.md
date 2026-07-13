# docs/

Working notes for this fork of DextER — environment setup gotchas, validation results,
anything that took real effort to figure out and would otherwise get re-discovered (or
forgotten) by whoever touches this repo next, including future Claude Code sessions.ß

Keep entries dated and specific (commands, file paths, exact numbers) so they stay
checkable later instead of just "trust me, it works."

- [environment-setup.md](environment-setup.md) — native (non-Docker) install on this
  4x TITAN RTX machine: CUDA toolkit, build gotchas, GPU/OOM constraints, data download.
- [new-server-migration.md](new-server-migration.md) — repo migration to a second
  4x TITAN RTX box: older driver forced a torch 2.8.0→2.6.0+cu118 downgrade, uv
  index-pinning gotchas, stale-extension-wheel-cache gotcha.
- [table-reproduce.md](table-reproduce.md) — validating the `dexter_repo`
  checkpoint: quality metrics, the chamfer/cmap measurement discrepancy, Isaac Gym
  success-rate setup (incl. the CPU-PhysX patch needed on this hardware); Part C adds
  the `dexter_repo_fixed` retrained-checkpoint comparison.
- [../visualizations/](../visualizations/README.md) — saved plots/overlays from
  investigations, organized by topic (e.g. OakBase↔DextER coordinate alignment).
- [oakbase-negation-steering.md](oakbase-negation-steering.md) — negation-steering
  (SMC) research: OakBase forbidden-region join key chain, coordinate alignment with
  DextER's contact decoding frame, and open items before reward implementation.
- [base-negation-probe.md](base-negation-probe.md) — base DextER (no steering) probedß
  on negation across 4 objects × 3 prompt conditions: the ECoT meta-prompt template
  gotcha, the sampling-temperature diversity check, FRC/leak-rate/CD/Con results, and
  the resulting go/no-go for SMC (knife handle/blade is the only positive case).
- [grounding-network/](grounding-network/README.md) — the s_phi part-grounding
  probe built for SMC steering (PartField+CLIP recon → feature cache/gate →
  probe training/eval → inference interface). Start at that folder's README.
- **AAAI main-table effort (negative compositional grasp guidance), 라운드별 서사**
  — 각 문서는 핵심만 추린 것이고 상세 원자료는 `scratch/main/round*/`의 `*_report.md`를
  가리킨다. 순서대로 읽을 것:
  - [maintable_part1.md](maintable_part1.md) — round1: Gate 0 → main table v1
    (SMC(decompose-C) 재프레이밍 포함).
  - [maintable_part2.md](maintable_part2.md) — round2: N=16 정밀 재측정. "선택이 생성보다
    큰 병목"(headroom 갭 구조적) + 토큰 reward가 위반 44% 놓침 발견.
  - [maintable_part3.md](maintable_part3.md) — round3: 사후 개선 3종 채택 — 안정성 인지
    선택 **R3a**(Q1 최대) + GT-leak 없는 문턱 **T1**(10mm) + potential **P1**(연속 hinge).
  - [maintable_part4.md](maintable_part4.md) — round3.5+3.6: **SMC steering 최종 판정**.
    λ 상향 스윕은 구조적 발동 불가(BLOCKED), 양방향 potential로 발동 복원해도 BoN에 패배
    → 재조준. replay 게이트(생성 없이 발동성 예측, self-val 0.0) 방법론 포함.
  - [maintable_part5.md](maintable_part5.md) — round4: headline을 **[decompose → BoN-A →
    R3a+T1]** 로 확정. LLM 분해기(API 부재로 수동 캐시 우회) + main table v4(BoN-A 0.469) +
    분석 섹션(contact-action 불일치/miss rate/다양성 트레이드오프/예산 곡선) + R5 준비.
  - [maintable_scripts_reference.md](maintable_scripts_reference.md) — 위 전 라운드의
    재사용 스크립트 카탈로그(무엇이 뭘 하고 어떻게 다시 쓰는지).
