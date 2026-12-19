# FedProp — index (start here)

This index lists everything on FedProp (communication-free feature propagation for subgraph federated GNNs). Last updated 2026-12-18. Its source is `docs/research/00_INDEX.md` in the FP repo; publish it with `scripts/docs/publish_research_docs.sh`.

## Where things live

| What | Where |
|---|---|
| Drive home (this folder) | [ResearchHub/fedprop](https://drive.google.com/drive/folders/1FrFP3S5NqSumqMEJeU6YfY4Y4kSqE3_q), on the personal Drive and synced with the INESC cluster |
| Results and run artifacts | [ResearchHub/studies/fedprop](https://drive.google.com/drive/folders/1V2RY7ggO86YkPpf1d33ymcpPTTrqGsfn) |
| Code | GitHub `BrianBosho/FP` (branch `main`); `docs/research/` holds the markdown sources of the docs below |
| Experiment tracking | W&B project `bosho/fedprop-v2` on the CoreWeave host (`https://forge.coreweave.com/wandb/bosho/fedprop-v2`); upload with `scripts/wandb_sync.py <results_dir> --group <study>` |
| ecegpu environment | `/sharedscratch/bkipkiru/envs/fedprop-cu121`; datasets in `/sharedscratch/bkipkiru/data/fedgnn-datasets` (`FEDPROP_DATASETS_DIR`) |
| Env check / smoke job | cluster-ops `slurm/ecegpu/fp_env_check.sbatch` |

## Read first

1. [FedProp top ideas for extension](https://docs.google.com/document/d/1z4-WGWZRw708Yzo-Joi_fb6qZPjtWtgXWzLMV_Lz72Q): what to build next, beyond node classification.
2. [Synthesis and directions (decision document)](https://docs.google.com/document/d/1_ChpYcgGHe1E6slsj7yZMD_TTTi-Rm_xv5AOIiXRGMg): the open decisions, the reframing and the paper shape.
3. [Technical review of the AAAI manuscript](https://docs.google.com/document/d/1rox25kjtP4G-uu0OcCdmOIdqcAg1iRwDnZYKGzTPPGY): errors found and fixes needed.
4. [Experiment plan v2 (draft)](https://docs.google.com/document/d/1QBZgNy24r4bk5mA5YsW-ZApcSROQIeYpA2OsZ1Yk17k): studies S0–S7 and the W&B layout.
5. [Paper experiment map (v2)](https://docs.google.com/document/d/1rz-i1SlpgVrFJBA3xyxd4_aXEWKZXT5SCkuYRIesyHs): paper sections → tables → studies → jobs, with early results.
6. [Propagator analysis (live report)](https://docs.google.com/document/d/1TTKU0D2VB2iEPYceB4BFVUis17_vl8gWLMmEl5RA2Kw): per-cell accuracy, paired gains over zero fill, gap closed, cost; regenerated as runs finish.

## 01_paper — [folder](https://drive.google.com/drive/folders/1wCxhLaTwVFTzqWyx932W_grTzh5FPZrp)

- [FedProp_Manuscript_AAAI (original)](https://drive.google.com/file/d/10suLkYzClSQHJR-5ecjDHx65bbD2cYe7)
- [FedProp_IEEE_Conference_paper_draft (9)](https://drive.google.com/file/d/1YAiZztncEjrsB4IEv3Q7m1AUEmbltu3r)
- [FedProp_Submission_Condensed + Appendix (3)](https://drive.google.com/file/d/1G3L71pUvEVGUak4lKtYDmBZnvqqRfFtj)
- [Technical review of the AAAI manuscript](https://docs.google.com/document/d/1rox25kjtP4G-uu0OcCdmOIdqcAg1iRwDnZYKGzTPPGY)

## 02_literature — [folder](https://drive.google.com/drive/folders/1AiLD1zlJFboZo5UuvPJrYaS525Uund8X)

New (2026-12):
- [Lit A — Feature propagation lineage, halo imputation and scale](https://docs.google.com/document/d/1n5nsTF0UvFtk0ZH3wrlNhViYfhQqK2QHhHlLpMGH3Ao)
- [Lit B — Theory roadmap](https://docs.google.com/document/d/1GzeF9DWTaRi0ed_A_x1o28MXbFC6LevEsQAsQx5kLGI)
- [Lit C — Tasks and settings beyond node classification](https://docs.google.com/document/d/1jaQMtpk3WWDX9TEk4XzvbgbRLXceZ-VBW_-jQrtOufE)

Earlier:
- [FedProp Literature Synthesis and Borrowing Map](https://docs.google.com/document/d/1vu2oaOJMsVEbCy8KCjYKtgMRHUjz1mMSmC8ZdHEl3WI)
- [FedProp_Literature_Experimental_Review](https://docs.google.com/document/d/16GuIs14Vlp6X-k0Y1pGigcVM2bDHT_Jycds2yv-YawI)
- [Lit Review](https://docs.google.com/document/d/1x7gtendu3Q7jyoWqeMzJc9qv0_pzWoDgYw2PRXu1N8U)
- [FedProp references](https://docs.google.com/document/d/1OS1S8jr8FGzHm4Qa6fL0MF4rdsbfJe1PhKgU4VIslvc)
- [Graph Propagation Algorithms Analysis](https://docs.google.com/document/d/1xXn2IVfIL42_J1TAI_H-3VIpsujrUIpaE70vBj5FElw)

## 03_ideas_and_directions — [folder](https://drive.google.com/drive/folders/1i6kUZScUjSgmWaTHnmCOsBzSDNXq3Jy1)

- [FedProp top ideas for extension](https://docs.google.com/document/d/1z4-WGWZRw708Yzo-Joi_fb6qZPjtWtgXWzLMV_Lz72Q)
- [Synthesis and directions (decision document)](https://docs.google.com/document/d/1_ChpYcgGHe1E6slsj7yZMD_TTTi-Rm_xv5AOIiXRGMg)
- [FedProp build-on plan](https://docs.google.com/document/d/1JiqeMovV24514D8LOH3rX3wHHFI3cDLPeK2XrQJLcqw): how weak-margin papers got in, FedGraph/OpenFGL integration, heterophily, AML and traffic
- [FedProp directions already explored (inventory)](https://docs.google.com/document/d/1XhGbIMDYU_-Bk-1e0GbWppWu2Onqp6hYj5lEOBhEYrI): everything tried or planned before v2, with status and results
- [Reformulated FedProp Methodology](https://docs.google.com/document/d/1vc12IAxzWH7FNSRcHscyqOPms22VwwQ_oabtcL-GwAg)
- [Propagation approach](https://docs.google.com/document/d/1FSBor-GlQuGe5u6eQHBa-xYJ7lPuMK7PsemFJI3-8aw)

## 04_experiments — [folder](https://drive.google.com/drive/folders/1p2KCLdyKHmTzWn8Ve_VBOTJZG2QDWwbI)

- [Paper experiment map (v2)](https://docs.google.com/document/d/1rz-i1SlpgVrFJBA3xyxd4_aXEWKZXT5SCkuYRIesyHs): current
- [Propagator analysis (live report)](https://docs.google.com/document/d/1TTKU0D2VB2iEPYceB4BFVUis17_vl8gWLMmEl5RA2Kw); CSVs in ResearchHub/studies/fedprop/reports/propagators
- [Experiment plan v2 (draft)](https://docs.google.com/document/d/1QBZgNy24r4bk5mA5YsW-ZApcSROQIeYpA2OsZ1Yk17k): current
- [FedProp_Experimental_Design_Locked](https://docs.google.com/document/d/12NapGGlI_dbrMNq41DY2nIvUw80iW4mhVcQMnwyGQNY)
- [FedProp_Experimental_Plan](https://docs.google.com/document/d/1j7Fj9cIbmR1y0XykFgl6n5ISszjGqvACTPz2NIP53R8)
- [FedProp_Complete_Experimental_Report](https://docs.google.com/document/d/19VSJYHKSypmUnpELBx9ABAmd3sBUwnRzAYWwnc47YXs)
- [EXPERIMENT_PROTOCOL](https://docs.google.com/document/d/13dusgXpzxQnYrDnS2JphJ-aBdwjjzaiWeqvXMjMMkck)
- [EXPERIMENT_STRATEGY_ANCHOR_FIRST](https://docs.google.com/document/d/1HZk8F88SFGrxVsSftUAhTNPGFd7F9zGUNhKcsobdrTM)
- [FedProp_Data_Results_Catalog](https://docs.google.com/document/d/15CAwn7OsS71uDtrc-T8qbkdBa7NdmMVpEclVoRIrZco) (plus [an older copy](https://docs.google.com/document/d/1-C6P1AbchHPCvnqcsBti92toTcinVygm7uEyY-mvKvY))
- [FedProp code and experiments documentation](https://docs.google.com/document/d/1KLUUmWauaExYDhBAS2USj0w9KtxFXEIi_geqJcMQSAs)

## 05_revision_tracking — [folder](https://drive.google.com/drive/folders/1GL0K_UmmzdNpP39f0NK_04Zs-EczAFys)

- [FedProp_Revision_Checklist_v4](https://docs.google.com/document/d/14AfH7Diku00hLM3ERVsGu139JM96G5NMaqSPcez_Lb0): latest
- [FedProp_TMLR_Change_Catalog](https://docs.google.com/document/d/13LlSE2vvfd7bsuMJ3OZAzDbWOkmi427iK7sfjtKE2D8)
- [FedProp todo](https://docs.google.com/document/d/1TKDlW-N_T9wTskmyQQHYXPe2o1zXclO93-Lfcz7NL9o)
- [FedProp_Revision_Checklist_v3](https://docs.google.com/document/d/19WxSRqW7_PS6sOvxHwZH5CEaClsKtkiMqyERN0DUJWY) and [its second copy](https://docs.google.com/document/d/1o2MZ0WnYKNQdRok7u_3DZ09-YiU0IxULjgpAwJNX_6s)

## 06_propagator_paper — [folder](https://drive.google.com/drive/folders/1IewcfGB3NSzGcXuuSR780y2fHvDhZzsj)

- [CIKM Short Paper Revision Plan — Propagation Operators](https://docs.google.com/document/d/1Xh9bUeUlTt7YEfAtY0uTy57KxwPYIjg_0yNyMZ3ubG8)
- [On the Role of Propagation Operators](https://docs.google.com/document/d/1hMwK78oTa_5M9PhBJ8-i5Ax05aaACJLIRAkTuyFjKOI)
- [Propagator Evaluation — Full Results Report](https://docs.google.com/document/d/1UAxkirijnE2aVC0A9OpXRBgPxGXRRK1XqQJ58hYeRFg)
- [Subgraph-FL Propagator Analysis Paper Proposal](https://docs.google.com/document/d/1cAxpimOfKcLpBBOfAaNA7p3yl_KCRiCkZwoNLRhv2xk)
- PDFs: [Anchor-first execution plan](https://drive.google.com/file/d/1Q-MlPLtVR3eHMS8ZvVG7wChkGsXthVUT), [Reconciliation](https://drive.google.com/file/d/1BMLPkMwP_MkPZ4sjd7abKY-KWmbdxRGe), [Simple explainer](https://drive.google.com/file/d/1R3Th92NdZwghK9ibelYgR7a7a5AUegdf)
- propagator_analysis_proto: [from Drive root](https://docs.google.com/document/d/1PyrX71EkDlKpM2PqPK365YzhVdZzTBNqrIswqJAvtL4) and [from FedProp review](https://docs.google.com/document/d/1b24ZIV31eWsPWgOh7fvKhiGznox58f9nsFGYGsaVrvE)

## 07_presentations — [folder](https://drive.google.com/drive/folders/1LCrlKYkFz8kUgqBSj1VMur32lKwQmcAj)

- [FedProp Poster](https://docs.google.com/presentation/d/1T8q6eCLWpcdv8X0DlrZbhLx5zwuVVDTFLsOMU2ruh5U)

## 99_archive — [folder](https://drive.google.com/drive/folders/1vMQVv70nWxK_Z4vAPB0aFQJPf3Q01qLO)

- FedProp-2024-ray-prototype: the old top-level `FedProp` Drive folder, including its `.git`.

## On the CMU Drive (linked here, not moved)

These files belong to the CMU account. Files can't move between the two accounts, so they stay where they are and are linked here.

Papers and drafts:
- FGML folder ([folder](https://drive.google.com/drive/folders/1k8FopSbqJBkVjsHkNYHGEI9_9nlppMqM)): MLSys FedProp paper Draft, MLSys FGML Paper, the paper outlines, FedProp Paper Draft, [FedProp Paper Plan](https://docs.google.com/document/d/1fVcy8eEKVsfpY6JNN8I_ehYFb4vjlV_K3x7tHw-MhTI), [FedProp Review](https://docs.google.com/document/d/1Sdd8uHpScZUhYOIgTijvGi_V-JO46rhWPPBbybt7hYM)
- FedProp folder ([folder](https://drive.google.com/drive/folders/1fN75HUN5WXAoM-I15IhYv1rZJsaB3nTw)), with [FedProp_Manuscript AAAI.pdf](https://drive.google.com/file/d/1l3zhV1ZdtafhVdM-yHZmbTQ4QN_mHXuH)
- [FedProp Manuscript (IEEE) pdf](https://drive.google.com/file/d/1ro9rt3zhaKsjQNli4GwjxQJHldgdIPoS) · [Submission Condensed + Appendix pdf](https://drive.google.com/file/d/1W5KofpleTc80c0NxxktTFmlnkbDoCQyL) · [FedProp.pdf](https://drive.google.com/file/d/1RXz8VH1eb1enN1dVdj__T1Pb_sMkF75y)
- [Federated Training of GNNs with Missing Information Using Feature Propagation](https://docs.google.com/document/d/1IOrL_bTqQYm1hFFmylMTfVYnX6LEkVEBDFW_alWqmvg) (plus [a copy](https://docs.google.com/document/d/1dmFEBRCmxxYy3zVJXHwSjEblUwPTWV2PWJPieGS0LjQ))
- [Convergence of the Propagation Algorithm](https://docs.google.com/document/d/1JCl6OP7SRR28MSB5mRQJqDCE4nf6Cu8h8iCvskR_-Jk)

Notes and planning:
- [Project Overview: FedProp](https://docs.google.com/document/d/1pyibisZPx1i0ob_E1oWLLoIZkKrk8mvJnQGwvlfiFrc) · [FedProp related resources](https://docs.google.com/document/d/1LKtTIvEZ47gSi_IJRDa8OBXc86s7Wmwhl6bx_M6me2U)
- [FGML Review Notebook](https://docs.google.com/document/d/1aA0-qKf_tK7ZouHPrt9-BjCL6JIzYcSQML6Fr0ipHEs) · [FGML Notebook](https://docs.google.com/document/d/1hsFQLFIYleOP3qk7Q_FBUkeKnLnmM5PGqIkn9Tlat-0) · [FGML Work](https://docs.google.com/document/d/1EGwu3ddUFq9v2Z_5Av_oa3NiKa70aNecWMrf-x9Q1f0)
- [FedProp Hyperparameters](https://docs.google.com/document/d/1y0H0MT8lm9AGyX_QoKEm2QvLMA_omCZ2VzGnaW0IVbg) · [Ablations for FedProp (sheet)](https://docs.google.com/spreadsheets/d/1A_VETRsAxFzn0BnAX2M9O6MHhE8BtTzaBnJVFIVuBHg)
- Meetings: [2026-07-21 FedProp sync](https://drive.google.com/drive/folders/1bBHixqLQD5ArIgGm82oFrfRQobcWw3JI) · [2026-06-14 Sync on FedProp](https://drive.google.com/drive/folders/1y54mDX_XDKgjqaqXbIBNBzTKiKV22MFO) · [Supervisor Meetings](https://docs.google.com/document/d/10G-uoTAjEfJGLmTUya98Qi1_FPlT70bwiojj7OARYso) · [Edge AI Lab Upcoming Publications](https://docs.google.com/spreadsheets/d/1KbT2fg5WOfeGYvUm9G3EqOxgyuwNOYo24VxUs_9Etus)

Slides and figures:
- [FedProp Presentation](https://docs.google.com/presentation/d/1XbX8OTeqLPTt48P5AYZ8a-ndZegrcn_OqCZcyumv4LU) · [FedProp Poster (slides)](https://docs.google.com/presentation/d/137DF-g5D9s3aqO6Z6Gu88AoYw7iwEp-XdfuUblSytRI) · [FedProp slides](https://docs.google.com/presentation/d/1iadfTC290z3UL6IPP11ePQb_4E2_l0coKEbMxbmGyFE) · [FedProp.drawio](https://drive.google.com/file/d/17panWlKt9TOvJtq9NGv6fKYPqLhhWSmA)

## Conventions

- Write a new doc in `docs/research/` in the FP repo, then publish it into the matching subfolder: `scripts/docs/publish_research_docs.sh <file.md> <subfolder> "<title>"`. A republish keeps the same link.
- Experiment runs: one W&B group per study (S0…S7), run name `{dataset}-{method}-b{beta}-s{seed}`. Raw results are copied to `ResearchHub/studies/fedprop/<study>/`.
